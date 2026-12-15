"""Lossless MKV subtitle remuxer (`subsync mux`) with ffprobe stream/duration verification."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# Mapping between common 2-letter / filename language tags and Matroska ISO-639-2/B codes + track titles
_LANG_SPEC_MAP: Dict[str, Tuple[str, str, str]] = {
    "fr": ("fr", "fre", "Français"),
    "fre": ("fr", "fre", "Français"),
    "fra": ("fr", "fre", "Français"),
    "french": ("fr", "fre", "Français"),
    "vostfr": ("fr", "fre", "Français (VOSTFR)"),
    "en": ("en", "eng", "English"),
    "eng": ("en", "eng", "English"),
    "english": ("en", "eng", "English"),
    "es": ("es", "spa", "Español"),
    "spa": ("es", "spa", "Español"),
    "de": ("de", "ger", "Deutsch"),
    "deu": ("de", "ger", "Deutsch"),
    "ger": ("de", "ger", "Deutsch"),
    "it": ("it", "ita", "Italiano"),
    "ita": ("it", "ita", "Italiano"),
    "pt": ("pt", "por", "Português"),
    "por": ("pt", "por", "Português"),
    "nl": ("nl", "dut", "Nederlands"),
    "dut": ("nl", "dut", "Nederlands"),
    "nld": ("nl", "dut", "Nederlands"),
    "pl": ("pl", "pol", "Polski"),
    "pol": ("pl", "pol", "Polski"),
    "ru": ("ru", "rus", "Русский"),
    "rus": ("ru", "rus", "Русский"),
    "ja": ("ja", "jpn", "日本語"),
    "jpn": ("ja", "jpn", "日本語"),
}

# Equivalent 3-letter codes in Matroska (ISO-639-2/B vs ISO-639-2/T)
_ISO2_EQUIV_GROUPS = [
    {"fr", "fre", "fra"},
    {"en", "eng"},
    {"es", "spa"},
    {"de", "ger", "deu"},
    {"it", "ita"},
    {"pt", "por"},
    {"nl", "dut", "nld"},
    {"pl", "pol"},
    {"ru", "rus"},
    {"ja", "jpn"},
]


def _normalize_mux_lang(code: Optional[str]) -> Tuple[str, str, str]:
    """Return `(iso1, matroska_iso2, display_title)` for a language tag."""
    raw = (code or "fr").strip().lower()
    if raw in _LANG_SPEC_MAP:
        return _LANG_SPEC_MAP[raw]
    if len(raw) == 2:
        return (raw, raw, raw.upper())
    if len(raw) == 3:
        return (raw[:2], raw, raw.upper())
    return ("fr", "fre", "Français")


def _same_language(tag_a: Optional[str], tag_b: Optional[str]) -> bool:
    a = (tag_a or "").strip().lower()
    b = (tag_b or "").strip().lower()
    if not a or not b:
        return False
    if a == b:
        return True
    for grp in _ISO2_EQUIV_GROUPS:
        if a in grp and b in grp:
            return True
    return False


@dataclass
class SidecarSubtitle:
    """Discovered external `.srt` file matching an `.mkv` video."""

    path: Path
    iso1: str
    iso2: str
    title: str
    is_default_hint: bool = False
    is_forced_hint: bool = False
    priority: int = 0


@dataclass
class MuxFileResult:
    """Result of muxing external subtitles into a single `.mkv` container."""

    mkv_path: Path
    sidecars: List[Path] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    status: str = "PENDING"  # "MUXED" | "SKIPPED" | "DRY_RUN" | "FAILED"
    removed_internal_subs: int = 0
    backup_path: Optional[Path] = None
    elapsed_seconds: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mkv_path": str(self.mkv_path),
            "sidecars": [str(p) for p in self.sidecars],
            "languages": list(self.languages),
            "status": self.status,
            "removed_internal_subs": self.removed_internal_subs,
            "backup_path": str(self.backup_path) if self.backup_path else None,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "error": self.error,
        }


@dataclass
class MuxSummary:
    """Summary across a batch/directory MKV muxing operation."""

    target_path: Path
    total_mkv_files: int
    muxed: int
    skipped: int
    failed: int
    dry_run: bool
    elapsed_seconds: float
    results: List[MuxFileResult] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        if self.failed > 0:
            return 2 if self.muxed > 0 else 1
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_path": str(self.target_path),
            "total_mkv_files": self.total_mkv_files,
            "muxed": self.muxed,
            "skipped": self.skipped,
            "failed": self.failed,
            "dry_run": self.dry_run,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


def _probe_media_json(path: Path) -> Dict[str, Any]:
    """Run `ffprobe` on `path` and return parsed JSON streams & format metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path.name}: {proc.stderr.strip()}")
    return json.loads(proc.stdout or "{}")


def discover_sidecar_subtitles_for_mkv(
    mkv_path: Path,
    allowed_langs: Optional[Sequence[str]] = None,
) -> List[SidecarSubtitle]:
    """
    Find external `.srt` sidecar files next to `mkv_path` matching `<mkv_stem>.*srt`.
    Ignores `.raw.srt` and `.bak` files. If both `<stem>.fr.synced.srt` and `<stem>.fr.srt`
    exist for the same language, prefers `.synced.srt` (or newest valid file).
    """
    parent = mkv_path.parent
    stem = mkv_path.stem
    if not parent.is_dir():
        return []

    allowed_norm = None
    if allowed_langs:
        allowed_norm = {_normalize_mux_lang(l)[0] for l in allowed_langs if l}

    best_by_lang: Dict[str, SidecarSubtitle] = {}

    for entry in sorted(parent.iterdir()):
        if not entry.is_file():
            continue
        name = entry.name
        name_lower = name.lower()
        if not name_lower.endswith(".srt"):
            continue
        if name_lower.endswith(".raw.srt") or ".cand" in name_lower or ".cached_fb." in name_lower:
            continue
        if not name.startswith(stem):
            continue
        suffix_part = name[len(stem) : -4]  # strip stem and '.srt'
        if suffix_part and not suffix_part.startswith("."):
            continue

        try:
            if entry.stat().st_size < 32:
                continue
        except OSError:
            continue

        tokens = [t.lower() for t in suffix_part.lstrip(".").split(".") if t]
        is_synced = "synced" in tokens
        is_default = "default" in tokens
        is_forced = "forced" in tokens
        is_clean_ref = "clean" in tokens

        detected_lang: Optional[str] = None
        for tok in tokens:
            if tok in ("synced", "default", "forced", "sdh", "hi", "cc", "clean"):
                continue
            if tok in _LANG_SPEC_MAP:
                detected_lang = tok
                break
        if detected_lang is None:
            # Bare `<stem>.srt` or `<stem>.synced.srt` defaults to French ('fr') unless filtered out
            detected_lang = "fr"

        iso1, iso2, title = _normalize_mux_lang(detected_lang)
        if allowed_norm is not None and iso1 not in allowed_norm:
            continue

        if is_forced:
            title = f"{title} (Forced)"

        # Priority: `.synced.srt` > `.clean.srt` > `.default.srt` > `.fr.srt` > `.srt`
        prio = (10 if is_synced else 0) + (5 if is_clean_ref else 0) + (3 if is_default else 0) + (2 if len(tokens) >= 1 else 0)
        cand = SidecarSubtitle(
            path=entry,
            iso1=iso1,
            iso2=iso2,
            title=title,
            is_default_hint=is_default,
            is_forced_hint=is_forced,
            priority=prio,
        )
        key = f"{iso1}:forced" if is_forced else iso1
        prev = best_by_lang.get(key)
        if prev is None or cand.priority > prev.priority:
            best_by_lang[key] = cand

    # Sort deterministic: French first if present, then alphabetical
    return sorted(
        best_by_lang.values(),
        key=lambda c: (0 if c.iso1 == "fr" else 1, c.iso1, 1 if c.is_forced_hint else 0),
    )


def mux_single_mkv(
    mkv_path: Path,
    allowed_langs: Optional[Sequence[str]] = None,
    replace_existing_lang: bool = True,
    default_lang: Optional[str] = "fr",
    keep_external: bool = True,
    backup: bool = False,
    dry_run: bool = False,
) -> MuxFileResult:
    """
    Losslessly remux matching external `.srt` sidecar files into `mkv_path` as internal
    Matroska `subrip` (`srt`) tracks, verifying output integrity via `ffprobe` before
    atomically replacing the original `.mkv`.
    """
    t0 = time.monotonic()
    res = MuxFileResult(mkv_path=mkv_path)

    sidecars = discover_sidecar_subtitles_for_mkv(mkv_path, allowed_langs=allowed_langs)
    if not sidecars:
        res.status = "SKIPPED"
        res.elapsed_seconds = time.monotonic() - t0
        return res

    res.sidecars = [s.path for s in sidecars]
    res.languages = [s.iso2 for s in sidecars]

    if dry_run:
        res.status = "DRY_RUN"
        res.elapsed_seconds = time.monotonic() - t0
        return res

    probe_before = _probe_media_json(mkv_path)
    streams_before = probe_before.get("streams") or []
    fmt_before = probe_before.get("format") or {}
    orig_duration = float(fmt_before.get("duration") or 0.0)
    orig_video_count = sum(1 for s in streams_before if s.get("codec_type") == "video")
    orig_audio_count = sum(1 for s in streams_before if s.get("codec_type") == "audio")

    if orig_video_count == 0:
        raise RuntimeError(f"Refusing to mux {mkv_path.name}: no video stream detected by ffprobe")

    # Identify which existing internal subtitle streams to keep vs replace
    kept_sub_stream_indices: List[int] = []
    removed_subs = 0
    for st in streams_before:
        if st.get("codec_type") != "subtitle":
            continue
        st_idx = int(st.get("index"))
        st_lang = (st.get("tags") or {}).get("language") or ""
        if replace_existing_lang and any(_same_language(st_lang, sc.iso2) for sc in sidecars):
            removed_subs += 1
            continue
        kept_sub_stream_indices.append(st_idx)

    res.removed_internal_subs = removed_subs

    tmp_mkv = mkv_path.with_name(f".{mkv_path.stem}.subsync_mux_tmp.mkv")
    if tmp_mkv.exists():
        try:
            tmp_mkv.unlink()
        except OSError:
            pass

    cmd: List[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(mkv_path)]
    for sc in sidecars:
        cmd.extend(["-sub_charenc", "UTF-8", "-i", str(sc.path)])

    # Map all non-subtitle streams (video, audio, attachments) + chapters + global metadata from input 0
    cmd.extend(["-map", "0:v", "-map", "0:a?"])
    for kept_idx in kept_sub_stream_indices:
        cmd.extend(["-map", f"0:{kept_idx}"])
    for i in range(len(sidecars)):
        cmd.extend(["-map", f"{i + 1}:0"])
    cmd.extend(["-map", "0:t?", "-map_metadata", "0", "-map_chapters", "0"])
    cmd.extend(["-c", "copy"])

    # Newly added subtitle tracks start at output subtitle stream index `len(kept_sub_stream_indices)`
    base_out_sub_idx = len(kept_sub_stream_indices)
    default_iso1 = _normalize_mux_lang(default_lang)[0] if default_lang else None

    # Clear default disposition on kept subtitle streams if we are setting a new default language
    if default_iso1 and any(sc.iso1 == default_iso1 for sc in sidecars):
        for k_pos in range(base_out_sub_idx):
            cmd.extend([f"-disposition:s:{k_pos}", "0"])

    for i, sc in enumerate(sidecars):
        out_s_idx = base_out_sub_idx + i
        cmd.extend([
            f"-c:s:{out_s_idx}", "srt",
            f"-metadata:s:s:{out_s_idx}", f"language={sc.iso2}",
            f"-metadata:s:s:{out_s_idx}", f"title={sc.title}",
        ])
        disp_flags: List[str] = []
        if sc.is_default_hint or (default_iso1 and sc.iso1 == default_iso1 and not sc.is_forced_hint):
            disp_flags.append("default")
        if sc.is_forced_hint:
            disp_flags.append("forced")
        cmd.extend([f"-disposition:s:{out_s_idx}", "+".join(disp_flags) if disp_flags else "0"])

    cmd.append(str(tmp_mkv))

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL)
        if proc.returncode != 0 or not tmp_mkv.exists():
            raise RuntimeError(f"ffmpeg remux failed: {proc.stderr.strip()}")

        # Strict verification via ffprobe before touching original MKV!
        probe_after = _probe_media_json(tmp_mkv)
        streams_after = probe_after.get("streams") or []
        fmt_after = probe_after.get("format") or {}
        new_duration = float(fmt_after.get("duration") or 0.0)
        new_video_count = sum(1 for s in streams_after if s.get("codec_type") == "video")
        new_audio_count = sum(1 for s in streams_after if s.get("codec_type") == "audio")
        new_sub_count = sum(1 for s in streams_after if s.get("codec_type") == "subtitle")
        expected_sub_count = len(kept_sub_stream_indices) + len(sidecars)

        if new_video_count != orig_video_count or new_audio_count != orig_audio_count:
            raise RuntimeError(
                f"Post-mux stream mismatch: video {orig_video_count}->{new_video_count}, "
                f"audio {orig_audio_count}->{new_audio_count}"
            )
        if new_sub_count != expected_sub_count:
            raise RuntimeError(
                f"Post-mux subtitle track count mismatch: expected {expected_sub_count}, got {new_sub_count}"
            )
        if orig_duration > 1.0 and abs(new_duration - orig_duration) > 1.5:
            raise RuntimeError(
                f"Post-mux duration drift detected: {orig_duration:.2f}s -> {new_duration:.2f}s"
            )

        if backup:
            bak_path = mkv_path.with_name(f"{mkv_path.name}.bak")
            shutil.copy2(mkv_path, bak_path)
            res.backup_path = bak_path

        os.replace(tmp_mkv, mkv_path)

        if not keep_external:
            for sc in sidecars:
                try:
                    sc.path.unlink()
                except OSError:
                    pass

        res.status = "MUXED"
        res.elapsed_seconds = time.monotonic() - t0
        return res

    except Exception:
        try:
            if tmp_mkv.exists():
                tmp_mkv.unlink()
        except OSError:
            pass
        raise


def mux_subtitles_into_mkv(
    target_path: Union[Path, str],
    recursive: bool = True,
    langs: Optional[Sequence[str]] = None,
    replace_existing_lang: bool = True,
    default_lang: Optional[str] = "fr",
    keep_external: bool = True,
    backup: bool = False,
    dry_run: bool = False,
    summary_json: Optional[Union[Path, str]] = None,
    quiet: bool = False,
) -> MuxSummary:
    """
    Scan a single `.mkv` file or directory of `.mkv` files and losslessly mux matching
    external `.srt` sidecar subtitles inside each `.mkv` container.
    """
    start_wall = time.monotonic()
    root = Path(target_path)
    if not root.exists():
        raise FileNotFoundError(f"Target path does not exist: {root}")

    if root.is_file():
        mkv_files = [root] if root.suffix.lower() == ".mkv" else []
    else:
        pattern_iter = root.rglob("*.mkv") if recursive else root.glob("*.mkv")
        mkv_files = sorted(
            p for p in pattern_iter
            if p.is_file() and not p.name.startswith(".") and ".subsync_mux_tmp" not in p.name
        )

    results: List[MuxFileResult] = []
    muxed = 0
    skipped = 0
    failed = 0

    for idx, mkv in enumerate(mkv_files, start=1):
        t0 = time.monotonic()
        try:
            r = mux_single_mkv(
                mkv_path=mkv,
                allowed_langs=langs,
                replace_existing_lang=replace_existing_lang,
                default_lang=default_lang,
                keep_external=keep_external,
                backup=backup,
                dry_run=dry_run,
            )
            if r.status in ("MUXED", "DRY_RUN"):
                muxed += 1
                if not quiet:
                    sc_names = ", ".join(p.name for p in r.sidecars)
                    print(
                        f"[{idx}/{len(mkv_files)}] {mkv.name}: {r.status} "
                        f"({sc_names} -> tracks={r.languages}, replaced={r.removed_internal_subs}) "
                        f"in {r.elapsed_seconds:.1f}s",
                        file=sys.stderr,
                    )
            else:
                skipped += 1
                if not quiet:
                    print(
                        f"[{idx}/{len(mkv_files)}] {mkv.name}: SKIPPED (no matching sidecar .srt)",
                        file=sys.stderr,
                    )
            results.append(r)
        except Exception as exc:
            failed += 1
            err_res = MuxFileResult(
                mkv_path=mkv,
                status="FAILED",
                elapsed_seconds=time.monotonic() - t0,
                error=str(exc),
            )
            results.append(err_res)
            if not quiet:
                print(f"[{idx}/{len(mkv_files)}] {mkv.name}: FAILED - {exc}", file=sys.stderr)

    summary = MuxSummary(
        target_path=root,
        total_mkv_files=len(mkv_files),
        muxed=muxed,
        skipped=skipped,
        failed=failed,
        dry_run=dry_run,
        elapsed_seconds=time.monotonic() - start_wall,
        results=results,
    )

    if summary_json is not None:
        jp = Path(summary_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(summary.to_json(indent=2), encoding="utf-8")

    if not quiet:
        print(
            f"\n[subsync mux] Terminé en {summary.elapsed_seconds:.1f}s : "
            f"{muxed} muxé(s), {skipped} ignoré(s), {failed} erreur(s) sur {len(mkv_files)} MKV.",
            file=sys.stderr,
        )

    return summary
