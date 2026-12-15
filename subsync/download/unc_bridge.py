"""Transparent WSL2 <-> Windows UNC network share bridge for `subsync series`.

On WSL2 Linux, Windows UNC paths like ``\\\\192.0.2.10\\Media\\Séries\\Show``
are not mounted in the Linux VFS unless manually mounted with ``sudo mount -t drvfs``
(which resets on reboot and suffers from slow 9P random seeks during video decoding).

When ``run_series_sync`` receives an unmounted UNC path on WSL2, this module transparently:
  1. Enumerates remote episodes via UTF-8 PowerShell (filtering ``--season`` / ``--episodes``
     before transferring any media bytes),
  2. Streams Episode N+1 onto fast local `/tmp` SSD storage in the background (overlapping
     SMB network I/O + FFmpeg media extraction with Episode N's GPU alignment),
  3. Atomically writes synchronized `.srt` sidecars back to the exact UNC destination and
     deletes each staged video immediately so `/tmp` usage stays minimal (~1–2 episodes max).
"""

from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from subsync.download.parser import SeriesEpisodeMetadata, parse_episode_video
from subsync.download.provider import SubtitleProvider, normalize_lang


def is_wsl_unmounted_unc_path(raw_path: Union[Path, str]) -> bool:
    s = str(raw_path or "").strip()
    if not (s.startswith("\\\\") or s.startswith("//")):
        return False
    if Path(s).exists():
        return False
    return sys.platform == "linux" and shutil.which("powershell.exe") is not None


def normalize_unc_string(raw_path: Union[Path, str]) -> str:
    s = str(raw_path).strip().replace("/", "\\")
    while s.startswith("\\\\\\"):
        s = s[1:]
    if not s.startswith("\\\\"):
        s = "\\" + s
    return s.rstrip("\\")


def _run_ps_utf8(ps_code: str, stdout_file=None, timeout: float = 300.0) -> subprocess.CompletedProcess:
    encoded = base64.b64encode(ps_code.encode("utf-16le")).decode("ascii")
    if stdout_file is not None:
        return subprocess.run(
            ["powershell.exe", "-NoProfile", "-EncodedCommand", encoded],
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=True,
        )
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-EncodedCommand", encoded],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=True,
    )


def _list_unc_videos(unc_dir: str, recursive: bool) -> Tuple[str, List[Dict[str, Any]]]:
    unc_b64 = base64.b64encode(unc_dir.encode("utf-8")).decode("ascii")
    rec_flag = "-Recurse" if recursive else ""
    ps_script = f"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$target = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String("{unc_b64}"))
if (-not (Test-Path -LiteralPath $target)) {{
    # Handle shell-corrupted accents in path segments by fuzzy matching segment-by-segment if needed
    $parts = $target.TrimStart("\\").Split("\\")
    if ($parts.Length -ge 3) {{
        $cur = "\\\\" + $parts[0] + "\\" + $parts[1]
        for ($i = 2; $i -lt $parts.Length; $i++) {{
            $seg = $parts[$i]
            $exact = Join-Path $cur $seg
            if (Test-Path -LiteralPath $exact) {{
                $cur = $exact
            }} else {{
                $prefix = $seg.Substring(0, 1)
                $cand = Get-ChildItem -LiteralPath $cur -Directory | Where-Object {{ $_.Name -like "$prefix*" }} | Select-Object -First 1
                if ($cand) {{ $cur = $cand.FullName }} else {{ throw "UNC directory not found: $target" }}
            }}
        }}
        $target = $cur
    }} else {{
        throw "UNC directory not found: $target"
    }}
}}
$item = Get-Item -LiteralPath $target
$rootFull = $item.FullName.TrimEnd("\\")
$vids = Get-ChildItem -LiteralPath $rootFull {rec_flag} -File |
    Where-Object {{ $_.Extension.ToLowerInvariant() -in @(".mkv", ".mp4", ".avi", ".m4v", ".webm", ".ts") }} |
    Sort-Object FullName
$existingSrts = @{{}}
Get-ChildItem -LiteralPath $rootFull {rec_flag} -Filter "*.srt" -File | ForEach-Object {{
    $existingSrts[$_.FullName] = [PSCustomObject]@{{
        size = [int64]$_.Length
        mtime = [double]([DateTimeOffset]$_.LastWriteTimeUtc).ToUnixTimeSeconds()
    }}
}}
$out = @()
foreach ($v in $vids) {{
    $rel = $v.FullName.Substring($rootFull.Length).TrimStart("\\")
    $out += [PSCustomObject]@{{
        unc_video = $v.FullName
        unc_dir = $v.DirectoryName
        stem = $v.BaseName
        rel_path = $rel
        size = [int64]$v.Length
    }}
}}
$res = [PSCustomObject]@{{
    resolved_root = $rootFull
    root_name = $item.Name
    videos = @($out)
    srts = $existingSrts
}}
ConvertTo-Json -InputObject $res -Compress -Depth 5
"""
    proc = _run_ps_utf8(ps_script, timeout=90.0)
    payload = json.loads(proc.stdout.strip())
    return str(payload["resolved_root"]), list(payload.get("videos") or []), dict(payload.get("srts") or {})


def _stage_unc_video(
    entry: Dict[str, Any],
    stage_series_root: Path,
    ref_lang: Optional[str],
) -> Tuple[Path, SeriesEpisodeMetadata]:
    from subsync.synchro import pixel_perfect

    rel_posix = entry["rel_path"].replace("\\", "/")
    local_video = stage_series_root / rel_posix
    local_video.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(entry["size"])

    if not (local_video.exists() and local_video.stat().st_size == expected_size):
        src_b64 = base64.b64encode(entry["unc_video"].encode("utf-8")).decode("ascii")
        dl_ps = f"""
$src = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String("{src_b64}"))
$fs = [System.IO.File]::Open($src, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
try {{
    $stdout = [Console]::OpenStandardOutput()
    $fs.CopyTo($stdout, 1048576)
    $stdout.Flush()
}} finally {{
    $fs.Close()
}}
"""
        tmp_part = local_video.with_name(local_video.name + ".part")
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                with open(tmp_part, "wb") as f_out:
                    _run_ps_utf8(dl_ps, stdout_file=f_out, timeout=300.0)
                actual_sz = tmp_part.stat().st_size
                if actual_sz != expected_size:
                    raise IOError(f"Size mismatch staging {local_video.name}: {actual_sz} != {expected_size}")
                tmp_part.replace(local_video)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                try:
                    if tmp_part.exists():
                        tmp_part.unlink()
                except OSError:
                    pass
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"Failed to stream {entry['unc_video']}: {last_err}")

    meta = parse_episode_video(local_video, probe_audio=(ref_lang is None))
    if meta is None:
        raise ValueError(f"Could not parse episode metadata from {local_video.name}")

    eff_lang = ref_lang or meta.audio_lang or "eng"
    pixel_perfect.prefetch_episode_media_async(str(local_video), ref_lang=eff_lang)
    return local_video, meta


def _upload_file_to_unc(local_file: Path, unc_dest: str) -> int:
    raw_bytes = local_file.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Refusing to upload empty subtitle file: {local_file}")
    dst_b64 = base64.b64encode(unc_dest.encode("utf-8")).decode("ascii")
    up_ps = f"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$dst = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String("{dst_b64}"))
$dir = [System.IO.Path]::GetDirectoryName($dst)
if ($dir -and -not (Test-Path -LiteralPath $dir)) {{
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
}}
$tmp = $dst + ".subsync_tmp"
$stdin = [Console]::OpenStandardInput()
$fs = [System.IO.File]::Open($tmp, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
try {{
    $stdin.CopyTo($fs, 65536)
    $fs.Flush()
}} finally {{
    $fs.Close()
}}
[System.IO.File]::Copy($tmp, $dst, $true)
[System.IO.File]::Delete($tmp)
$fi = Get-Item -LiteralPath $dst
Write-Output "$($fi.Length)"
"""
    encoded = base64.b64encode(up_ps.encode("utf-16le")).decode("ascii")
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            res = subprocess.run(
                ["powershell.exe", "-NoProfile", "-EncodedCommand", encoded],
                input=raw_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60.0,
                check=True,
            )
            out_txt = res.stdout.decode("utf-8", errors="replace").strip()
            written = int(out_txt.splitlines()[-1].strip())
            if written != len(raw_bytes):
                raise IOError(f"Remote byte mismatch on {unc_dest}: {written} != {len(raw_bytes)}")
            return written
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload {unc_dest}: {last_err}")


def _format_unc_output_path(
    entry: Dict[str, Any],
    meta: SeriesEpisodeMetadata,
    lang_iso1: str,
    out_pattern: str,
    stage_video_dir: Path,
    local_out_path: Path,
) -> str:
    # Map any file inside `stage_video_dir` cleanly onto `entry["unc_dir"]`
    try:
        rel_out = local_out_path.relative_to(stage_video_dir)
        return entry["unc_dir"].rstrip("\\") + "\\" + str(rel_out).replace("/", "\\")
    except ValueError:
        return entry["unc_dir"].rstrip("\\") + "\\" + local_out_path.name


def run_unc_series_sync(
    series_dir: Union[Path, str],
    target_lang: str,
    provider: Union[str, SubtitleProvider, Sequence[SubtitleProvider]],
    out_pattern: str,
    resolved_cache_dir: Path,
    max_episodes: Optional[int],
    episodes_filter: Optional[Sequence[int]],
    season_filter: Optional[int],
    dry_run: bool,
    skip_if_exists: bool,
    sync_fn: Optional[Callable[..., Any]],
    ref_lang: Optional[str],
    opensubtitles_api_key: Optional[str],
    save_raw_subtitle: bool,
    recursive: bool,
    task_timeout: float,
    hearing_impaired: bool,
    export_clean_ref: bool,
    summary_json: Optional[Union[Path, str]],
    mock_offset_s: float,
    quiet: bool,
):
    from subsync.download.pipeline import (
        EpisodeSyncResult,
        SeriesSyncSummary,
        _process_single_episode,
        create_provider_chain,
        format_series_output_path,
    )
    from subsync.synchro import pixel_perfect

    start_wall = time.monotonic()
    unc_root_req = normalize_unc_string(series_dir)
    resolved_unc_root, raw_videos, existing_srts = _list_unc_videos(unc_root_req, recursive=recursive)
    root_folder_name = resolved_unc_root.rsplit("\\", 1)[-1] or "Series"

    use_ramdisk = False
    try:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            use_ramdisk = shutil.disk_usage("/dev/shm").free >= int(4.5 * (1024 ** 3))
    except Exception:
        use_ramdisk = False
    stage_parent = "/dev/shm" if use_ramdisk else "/tmp"
    stage_base = Path(f"{stage_parent}/subsync_unc_{os.getpid()}")
    stage_series_root = stage_base / root_folder_name
    stage_series_root.mkdir(parents=True, exist_ok=True)

    lang_spec = normalize_lang(target_lang)
    providers = create_provider_chain(
        provider=provider,
        cache_dir=resolved_cache_dir,
        opensubtitles_api_key=opensubtitles_api_key,
        prefer_hearing_impaired=hearing_impaired,
        mock_offset_s=mock_offset_s,
    )
    provider_label = (
        provider if isinstance(provider, str) else ",".join(getattr(p, "name", "custom") for p in providers)
    )

    # Parse metadata on virtual paths BEFORE transferring `.mkv` files over SMB!
    ep_set = {int(e) for e in episodes_filter} if episodes_filter is not None else None
    skip_recent_s = float(os.environ.get("SUBSYNC_SKIP_RECENT_SECONDS", "0") or 0.0)
    now_epoch = time.time()

    filtered_entries: List[Tuple[Tuple[int, int, str], Dict[str, Any], SeriesEpisodeMetadata]] = []
    for v in raw_videos:
        virt_video = stage_series_root / v["rel_path"].replace("\\", "/")
        virt_meta = parse_episode_video(virt_video, probe_audio=False)
        if virt_meta is None:
            continue
        if season_filter is not None and virt_meta.season != int(season_filter):
            continue
        if ep_set is not None and virt_meta.episode not in ep_set:
            continue
        filtered_entries.append(((virt_meta.season, virt_meta.episode, v["rel_path"]), v, virt_meta))

    filtered_entries.sort(key=lambda t: t[0])
    if max_episodes is not None and int(max_episodes) >= 0:
        filtered_entries = filtered_entries[: int(max_episodes)]

    total_eps = len(filtered_entries)
    results: List[EpisodeSyncResult] = []
    succeeded = 0
    skipped = 0
    failed = 0

    reports_dir = resolved_cache_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    live_progress_path = reports_dir / "live_cli_progress.json"

    try:
        # Decide ahead of time which episodes actually need SMB `.mkv` staging (vs dry_run / skip)
        needs_stage: List[bool] = []
        planned_unc_outs: List[str] = []
        for _, v, virt_meta in filtered_entries:
            local_out = format_series_output_path(virt_meta, lang_spec.iso639_1, out_pattern)
            unc_out = _format_unc_output_path(
                v, virt_meta, lang_spec.iso639_1, out_pattern, virt_meta.video_path.parent, local_out
            )
            planned_unc_outs.append(unc_out)
            srt_info = existing_srts.get(unc_out)
            already_ok = bool(srt_info and int(srt_info.get("size", 0)) > 0)
            recently_synced = bool(
                already_ok and skip_recent_s > 0.0 and (now_epoch - float(srt_info.get("mtime", 0.0))) <= skip_recent_s
            )
            if dry_run or (skip_if_exists and already_ok) or recently_synced:
                needs_stage.append(False)
            else:
                needs_stage.append(True)

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="subsync_unc_prefetch") as stage_pool:
            prefetched: Dict[int, Future] = {}

            def _ensure_scheduled(target_i: int) -> None:
                if 0 <= target_i < total_eps and needs_stage[target_i] and target_i not in prefetched:
                    prefetched[target_i] = stage_pool.submit(
                        _stage_unc_video, filtered_entries[target_i][1], stage_series_root, ref_lang
                    )

            def _schedule_ahead(start_i: int, depth: int = 2) -> None:
                queued = 0
                for cand_i in range(start_i, total_eps):
                    if needs_stage[cand_i]:
                        _ensure_scheduled(cand_i)
                        queued += 1
                        if queued >= depth:
                            break

            # Kick off first 2 needed episodes immediately
            _schedule_ahead(0, depth=2)

            for idx0, (_, v_entry, virt_meta) in enumerate(filtered_entries):
                idx1 = idx0 + 1
                ep_start = time.monotonic()
                unc_video_path = Path(v_entry["unc_video"])
                unc_out_str = planned_unc_outs[idx0]
                local_out_path = format_series_output_path(virt_meta, lang_spec.iso639_1, out_pattern)

                if not needs_stage[idx0] and not dry_run:
                    # Skipped (either --skip-if-exists or SUBSYNC_SKIP_RECENT_SECONDS)
                    skipped += 1
                    res = EpisodeSyncResult(
                        video_path=unc_video_path,
                        series_name=virt_meta.series_name,
                        season=virt_meta.season,
                        episode=virt_meta.episode,
                        episode_title=virt_meta.episode_title,
                        audio_lang=ref_lang or "eng",
                        target_lang=lang_spec.iso639_1,
                        output_subtitle_path=Path(unc_out_str),
                        status="SKIPPED",
                        elapsed_seconds=time.monotonic() - ep_start,
                    )
                    if not quiet:
                        print(
                            f"[{idx1}/{total_eps}] {virt_meta.episode_code}: SKIPPED (already synced on UNC share)",
                            file=sys.stderr,
                        )
                    results.append(res)
                    continue

                if dry_run:
                    try:
                        res = _process_single_episode(
                            idx=idx1,
                            total_episodes=total_eps,
                            meta=virt_meta,
                            providers=providers,
                            lang_spec=lang_spec,
                            effective_audio_lang=ref_lang or "eng",
                            out_path=local_out_path,
                            resolved_cache_dir=resolved_cache_dir,
                            save_raw_subtitle=save_raw_subtitle,
                            export_clean_ref=export_clean_ref,
                            dry_run=True,
                            skip_if_exists=False,
                            task_timeout=task_timeout,
                            sync_fn=sync_fn,
                            quiet=quiet,
                        )
                        res.video_path = unc_video_path
                        res.output_subtitle_path = Path(unc_out_str)
                        succeeded += 1
                    except Exception as exc:
                        failed += 1
                        res = EpisodeSyncResult(
                            video_path=unc_video_path,
                            series_name=virt_meta.series_name,
                            season=virt_meta.season,
                            episode=virt_meta.episode,
                            episode_title=virt_meta.episode_title,
                            audio_lang=ref_lang or "eng",
                            target_lang=lang_spec.iso639_1,
                            output_subtitle_path=Path(unc_out_str),
                            status="FAILED",
                            error=str(exc),
                            elapsed_seconds=time.monotonic() - ep_start,
                        )
                    results.append(res)
                    continue

                local_video: Optional[Path] = None
                try:
                    _ensure_scheduled(idx0)
                    fut = prefetched.pop(idx0)
                    local_video, staged_meta = fut.result()

                    # Immediately schedule the NEXT 2 needed episodes so SMB stream + FFmpeg run while GPU aligns idx0!
                    _schedule_ahead(idx0 + 1, depth=2)

                    eff_audio = ref_lang or staged_meta.audio_lang or "eng"
                    local_out_path = format_series_output_path(staged_meta, lang_spec.iso639_1, out_pattern)
                    res = _process_single_episode(
                        idx=idx1,
                        total_episodes=total_eps,
                        meta=staged_meta,
                        providers=providers,
                        lang_spec=lang_spec,
                        effective_audio_lang=eff_audio,
                        out_path=local_out_path,
                        resolved_cache_dir=resolved_cache_dir,
                        save_raw_subtitle=save_raw_subtitle,
                        export_clean_ref=export_clean_ref,
                        dry_run=False,
                        skip_if_exists=False,
                        task_timeout=task_timeout,
                        sync_fn=sync_fn,
                        quiet=quiet,
                    )
                    if res.status == "SUCCESS" and local_out_path.exists():
                        _upload_file_to_unc(local_out_path, unc_out_str)
                        if export_clean_ref and res.clean_ref_subtitle_path and res.clean_ref_subtitle_path.exists():
                            unc_clean = _format_unc_output_path(
                                v_entry,
                                staged_meta,
                                eff_audio,
                                out_pattern,
                                staged_meta.video_path.parent,
                                res.clean_ref_subtitle_path,
                            )
                            _upload_file_to_unc(res.clean_ref_subtitle_path, unc_clean)
                            res.clean_ref_subtitle_path = Path(unc_clean)
                        res.video_path = unc_video_path
                        res.output_subtitle_path = Path(unc_out_str)
                        succeeded += 1
                    else:
                        raise RuntimeError(res.error or f"Unexpected status: {res.status}")
                except Exception as exc:
                    # Ensure next episodes still prefetch on failure
                    _schedule_ahead(idx0 + 1, depth=2)
                    failed += 1
                    res = EpisodeSyncResult(
                        video_path=unc_video_path,
                        series_name=virt_meta.series_name,
                        season=virt_meta.season,
                        episode=virt_meta.episode,
                        episode_title=virt_meta.episode_title,
                        audio_lang=ref_lang or "eng",
                        target_lang=lang_spec.iso639_1,
                        output_subtitle_path=Path(unc_out_str),
                        status="FAILED",
                        error=str(exc),
                        elapsed_seconds=time.monotonic() - ep_start,
                    )
                    if not quiet:
                        print(f"[{idx1}/{total_eps}] {virt_meta.episode_code}: FAILED - {exc}", file=sys.stderr)
                finally:
                    for p in (
                        local_video,
                        local_out_path,
                        local_out_path.parent / f"{virt_meta.video_path.stem}.en.srt",
                    ):
                        try:
                            if p is not None and p.exists():
                                p.unlink()
                        except OSError:
                            pass
                    if local_video is not None:
                        try:
                            with pixel_perfect._BUNDLE_LOCK:
                                dead = [k for k in pixel_perfect._BUNDLE_CACHE if str(local_video) in str(k)]
                                for k in dead:
                                    pixel_perfect._BUNDLE_CACHE.pop(k, None)
                        except Exception:
                            pass

                results.append(res)

                # Write live progress snapshot after every episode
                try:
                    wall_so_far = time.monotonic() - start_wall
                    done_n = len(results)
                    avg_ep = wall_so_far / max(1, done_n)
                    snap = {
                        "series_dir": resolved_unc_root,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                        "completed": done_n,
                        "total": total_eps,
                        "succeeded": succeeded,
                        "skipped": skipped,
                        "failed": failed,
                        "elapsed_seconds": round(wall_so_far, 1),
                        "avg_seconds_per_episode": round(avg_ep, 2),
                        "eta_minutes": round(((total_eps - done_n) * avg_ep) / 60.0, 1),
                        "last_episode": res.to_dict(),
                    }
                    tmp_p = live_progress_path.with_name(live_progress_path.name + ".tmp")
                    tmp_p.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
                    tmp_p.replace(live_progress_path)
                except Exception:
                    pass
    finally:
        shutil.rmtree(stage_base, ignore_errors=True)

    total_elapsed = time.monotonic() - start_wall
    summary = SeriesSyncSummary(
        series_dir=Path(resolved_unc_root),
        target_lang=lang_spec.iso639_1,
        provider=str(provider_label),
        total_episodes=total_eps,
        succeeded=succeeded,
        skipped=skipped,
        failed=failed,
        dry_run=dry_run,
        elapsed_seconds=total_elapsed,
        results=results,
    )

    if summary_json is not None:
        jp = Path(summary_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(summary.to_json(indent=2), encoding="utf-8")

    try:
        (reports_dir / "last_series_summary.json").write_text(summary.to_json(indent=2), encoding="utf-8")
    except Exception:
        pass

    if not quiet:
        print(summary.format_table(), file=sys.stderr)

    return summary
