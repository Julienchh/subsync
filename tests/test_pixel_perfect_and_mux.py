"""Unit & integration tests for Pixel-Perfect multi-modal engine, pipeline enhancements, and MKV muxer."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import numpy as np
import pytest

from subsync import cmdargs
from subsync.download.parser import SeriesEpisodeMetadata
from subsync.download.pipeline import (
    _compute_clean_ref_output_path,
    _maybe_stitch_extra_episodes,
    _prioritize_candidates_for_video,
)
from subsync.download.provider import SubtitleCandidate, SubtitleProvider
from subsync.muxer import discover_sidecar_subtitles_for_mkv, mux_subtitles_into_mkv
from subsync.synchro import pixel_perfect


class _DummyProvider(SubtitleProvider):
    name = "dummy"

    def __init__(self, cands_by_ep):
        self._cands_by_ep = cands_by_ep
        self.use_cache = False

    def search_subtitles(self, meta: SeriesEpisodeMetadata, lang: str):
        return list(self._cands_by_ep.get(meta.episode, []))

    def download_subtitle(self, candidate: SubtitleCandidate) -> bytes:
        return candidate.extra_metadata["payload"].encode("utf-8")


def test_l0_potts_continuous_master_has_zero_wobble():
    """Continuous WEB-DL/BluRay master with local jitter must solve to K=0 breaks (rigid median)."""
    rng = np.random.default_rng(42)
    true_b = -2.450
    sub_cues = []
    anchors = []
    for i in range(60):
        s_t = 10.0 + i * 25.0
        e_t = s_t + 2.2
        sub_cues.append((s_t, e_t, f"Cue {i}", False, False))
        jitter = float(rng.normal(0.0, 0.08))
        anchors.append(
            pixel_perfect.SemanticAnchor(
                cue_idx=i,
                sub_start=s_t,
                sub_end=e_t,
                target_start=s_t + true_b + jitter,
                target_end=e_t + true_b + jitter,
                weight=0.85,
                ref_text=f"Ref {i}",
            )
        )

    cue_b, k_breaks = pixel_perfect._solve_l0_potts_offsets(
        a=1.0,
        sub_cues=sub_cues,
        anchors=anchors,
        chapters_s=np.array([300.0, 900.0]),
        black_cuts_s=np.array([300.0, 900.0]),
    )
    assert k_breaks == 0
    assert np.allclose(cue_b, cue_b[0], atol=1e-6)
    assert abs(float(cue_b[0]) - true_b) < 0.04


def test_l0_potts_detects_hdtv_commercial_breaks_and_preserves_cold_open():
    """HDTV -> WEB-DL with 3 commercial breaks + short 2-line Cold Open must recover every act cleanly."""
    # Act 0 (Cold Open, 2 cues at 3s and 7s): offset = -12.80s -> wait, target >= 0 so raw at 15s & 19s -> 2.2s & 6.2s
    act_defs = [
        (2, 15.0, 4.0, -12.80),   # Cold Open: 2 cues!
        (20, 60.0, 15.0, -8.20),  # Act 1
        (20, 420.0, 15.0, -3.50), # Act 2
        (20, 780.0, 15.0, +1.90), # Act 3
    ]
    sub_cues = []
    anchors = []
    expected_b = []
    idx = 0
    for count, t0, step, b_val in act_defs:
        for k in range(count):
            s_t = t0 + k * step
            e_t = s_t + 2.0
            sub_cues.append((s_t, e_t, f"Dialogue {idx}", False, False))
            anchors.append(
                pixel_perfect.SemanticAnchor(
                    cue_idx=idx,
                    sub_start=s_t,
                    sub_end=e_t,
                    target_start=s_t + b_val,
                    target_end=e_t + b_val,
                    weight=0.90,
                    ref_text=f"Dialogue {idx}",
                )
            )
            expected_b.append(b_val)
            idx += 1

    cue_b, k_breaks = pixel_perfect._solve_l0_potts_offsets(
        a=1.0,
        sub_cues=sub_cues,
        anchors=anchors,
        chapters_s=np.array([45.0, 395.0, 755.0]),
        black_cuts_s=np.array([45.0, 395.0, 755.0]),
    )
    assert k_breaks == 3
    for i, exp in enumerate(expected_b):
        assert abs(float(cue_b[i]) - exp) < 0.05, f"Cue {i}: got {cue_b[i]:.3f}, expected {exp:.3f}"


def test_prioritize_candidates_prefers_webdl_over_hdtv_for_webdl_video(tmp_path: Path):
    vid = tmp_path / "Elementary.S03E08.1080p.WEB-DL.DD5.1.H.264-NTb.mkv"
    vid.write_bytes(b"00")
    meta = SeriesEpisodeMetadata(
        video_path=vid,
        series_name="Elementary",
        season=3,
        episode=8,
        release_tags=["1080p", "WEB-DL", "NTb"],
    )
    prov = _DummyProvider({})
    c_hdtv1 = SubtitleCandidate("dummy", "Elementary", 3, 8, "fr", "LOL", "u1", score=100.0)
    c_hdtv2 = SubtitleCandidate("dummy", "Elementary", 3, 8, "fr", "DIMENSION", "u2", score=95.0)
    c_webdl = SubtitleCandidate("dummy", "Elementary", 3, 8, "fr", "WEB-DL.NTb", "u3", score=70.0)

    ordered = _prioritize_candidates_for_video(meta, [(prov, c_hdtv1), (prov, c_hdtv2), (prov, c_webdl)])
    assert ordered[0][1].release_version == "WEB-DL.NTb"


def test_double_episode_stitching_concatenates_second_part(tmp_path: Path):
    vid = tmp_path / "Elementary.S01E23-E24.1080p.WEB-DL.mkv"
    vid.write_bytes(b"00")
    meta = SeriesEpisodeMetadata(
        video_path=vid,
        series_name="Elementary",
        season=1,
        episode=23,
        extra_episodes=[24],
    )
    srt_e23 = (
        "1\n00:00:10,000 --> 00:00:12,000\nPremière partie début.\n\n"
        "2\n00:41:00,000 --> 00:41:03,000\nPremière partie fin.\n"
    )
    srt_e24 = (
        "1\n00:00:08,000 --> 00:00:11,000\nDeuxième partie début.\n\n"
        "2\n00:40:30,000 --> 00:40:34,000\nDeuxième partie fin.\n"
    )
    cand24 = SubtitleCandidate(
        "dummy",
        "Elementary",
        1,
        24,
        "fr",
        "WEB-DL",
        "u24",
        extra_metadata={"payload": srt_e24},
    )
    prov = _DummyProvider({24: [cand24]})

    stitched = _maybe_stitch_extra_episodes(
        primary_srt_text=srt_e23,
        meta=meta,
        providers=[prov],
        lang_iso1="fr",
        video_duration_s=5100.0,  # 85 min double episode
    )
    assert "Première partie début." in stitched
    assert "Deuxième partie fin." in stitched
    # Second half final cue should now sit past 65 minutes (3900s)
    assert "01:2" in stitched


def test_lossless_mkv_muxer_replaces_same_lang_and_verifies_streams(tmp_path: Path):
    """Create a real MKV with video+audio+old FR+EN subs, mux new FR+EN sidecars, verify via ffprobe."""
    mkv_path = tmp_path / "Show.S01E01.mkv"
    old_fr = tmp_path / "old_fr.srt"
    old_en = tmp_path / "old_en.srt"
    old_fr.write_text("1\n00:00:00,500 --> 00:00:01,500\nAncien FR\n", encoding="utf-8")
    old_en.write_text("1\n00:00:00,500 --> 00:00:01,500\nOld sloppy EN\n", encoding="utf-8")

    # Build a valid 3-second MKV container with 1 video, 1 audio, and 2 internal subtitle streams
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "lavfi", "-i", "color=c=black:s=64x36:r=24:d=3.0",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3.0",
        "-i", str(old_en),
        "-i", str(old_fr),
        "-map", "0:v", "-map", "1:a", "-map", "2:0", "-map", "3:0",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "aac",
        "-c:s", "srt",
        "-metadata:s:s:0", "language=eng",
        "-metadata:s:s:1", "language=fre",
        str(mkv_path),
    ]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    old_fr.unlink()
    old_en.unlink()

    # Place validated external sidecar subtitles next to the MKV
    sidecar_fr = tmp_path / "Show.S01E01.fr.synced.srt"
    sidecar_en = tmp_path / "Show.S01E01.en.srt"
    sidecar_fr.write_text("1\n00:00:00,420 --> 00:00:01,800\nNouveau FR Pixel-Perfect\n", encoding="utf-8")
    sidecar_en.write_text("1\n00:00:00,420 --> 00:00:01,800\nRecalibrated EN\n", encoding="utf-8")

    discovered = discover_sidecar_subtitles_for_mkv(mkv_path)
    assert [d.iso1 for d in discovered] == ["fr", "en"]

    summary = mux_subtitles_into_mkv(
        target_path=tmp_path,
        replace_existing_lang=True,
        default_lang="fr",
        keep_external=True,
        backup=True,
        quiet=True,
    )
    assert summary.exit_code == 0
    assert summary.muxed == 1
    assert summary.results[0].removed_internal_subs == 2
    assert (tmp_path / "Show.S01E01.mkv.bak").exists()
    assert sidecar_fr.exists()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", str(mkv_path)],
        capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
    )
    streams = json.loads(probe.stdout)["streams"]
    sub_streams = [s for s in streams if s["codec_type"] == "subtitle"]
    assert len(sub_streams) == 2
    assert sub_streams[0]["tags"]["language"] == "fre"
    assert sub_streams[0]["disposition"]["default"] == 1
    assert sub_streams[1]["tags"]["language"] == "eng"
    assert sub_streams[1]["disposition"]["default"] == 0

    # Verify CLI argument parser for `subsync mux` and `--export-clean-ref`
    parsed_mux = cmdargs.parseCmdArgs(["subsync", "mux", str(tmp_path), "--langs", "fr,en", "--dry-run"])
    assert parsed_mux["subcommand"] == "mux"
    assert parsed_mux["mux_args"]["langs"] == ["fr", "en"]
    assert parsed_mux["mux_args"]["dry_run"] is True

    parsed_series = cmdargs.parseCmdArgs(["subsync", "series", str(tmp_path), "--export-clean-ref", "--jellyfin"])
    assert parsed_series["series_args"]["export_clean_ref"] is True
    parsed_clean_path = _compute_clean_ref_output_path(mkv_path, tmp_path / "Show.S01E01.fr.srt", "eng", "fr")
    assert parsed_clean_path.name == "Show.S01E01.en.srt"


def test_visual_sign_detection_and_clean_ref_export(tmp_path: Path):
    """Verify visual sign protection classifier (including Blacklist dossier signs & watermarks) and clean VO reference SRT exporter."""
    assert pixel_perfect._is_visual_sign("SAISIE D'UN LABO DE METH") is True
    assert pixel_perfect._is_visual_sign("{\\an8}TROIS SEMAINES AUPARAVANT") is True
    assert pixel_perfect._is_visual_sign("(N° 108)") is True
    assert pixel_perfect._is_visual_sign("Bonjour, comment ça va ?") is False
    assert pixel_perfect._is_visual_sign("QUOI ?!") is False
    assert pixel_perfect._CREDITS_NOISE_RE.search(
        pixel_perfect._strip_tags('Synchro par <FONT color="#B22222"> Elderfel</FONT>')
    )
    assert not pixel_perfect._CREDITS_NOISE_RE.search("On est synchro.")

    bundle = pixel_perfect.ReferenceBundle(
        ref_path=str(tmp_path / "ep.mkv"),
        duration_s=60.0,
        fps=23.976,
        audio_lang="eng",
        audio_16k=np.zeros(16000, dtype=np.float32),
        vad_100hz=np.zeros(100, dtype=np.float32),
        rms_db_100hz=np.zeros(100, dtype=np.float32) - 60.0,
        flux_100hz=np.zeros(100, dtype=np.float32),
        ref_intervals=[],
        chapters_s=[],
        black_cuts_s=[],
        shot_cuts_s=np.zeros(0),
        whisper_segments=[],
        whisper_emb=None,
        embedded_cues=[
            pixel_perfect.EmbeddedCue(
                start=2.500,
                end=4.200,
                text="Hello Sherlock.",
                clean_text="Hello Sherlock.",
                refined_start=2.840,
                refined_end=4.350,
                ctc_conf=0.85,
            )
        ],
        embedded_lang="eng",
        embedded_emb=np.ones((1, 384), dtype=np.float32),
        embedded_valid=True,
    )
    out_ref = tmp_path / "ep.en.srt"
    pixel_perfect.export_clean_reference_srt(bundle, str(out_ref))
    content = out_ref.read_text(encoding="utf-8")
    assert "00:00:02,840 --> 00:00:04,350" in content
    assert "Hello Sherlock." in content


def test_hybrid_raw_cache_skips_online_provider_on_clean_continuous_master(tmp_path: Path):
    """If `~/.cache/subsync/raw/<stem>.fr.raw.srt` aligns with 0 breaks, provider network search is skipped."""
    from subsync.download.pipeline import _process_single_episode
    from subsync.download.provider import normalize_lang

    vid = tmp_path / "Show.S01E01.1080p.WEB-DL.mkv"
    vid.write_bytes(b"00")
    cache_dir = tmp_path / "cache"
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True)
    cached_raw = raw_dir / "Show.S01E01.1080p.WEB-DL.fr.raw.srt"
    cached_raw.write_text(
        "1\n00:00:02,000 --> 00:00:04,000\nBonjour tout le monde.\n\n"
        "2\n00:00:06,000 --> 00:00:08,000\nTout est parfaitement calé.\n",
        encoding="utf-8",
    )

    class _FailIfCalledProvider(SubtitleProvider):
        name = "should_not_be_called"

        def search_subtitles(self, meta, lang):
            raise AssertionError("Network provider should NOT be queried when local raw cache is a clean continuous master!")

        def download_subtitle(self, cand):
            raise AssertionError("Should not download")

    def _mock_sync(sub_path, ref_path, out_path, **kw):
        Path(out_path).write_text(Path(sub_path).read_text(encoding="utf-8"), encoding="utf-8")
        return {
            "offset_seconds": -0.120,
            "speed_factor": 1.0,
            "correlation_score": 0.96,
            "window_offsets": [(2.0, 8.0, -0.120, 0.96)],
        }

    meta = SeriesEpisodeMetadata(video_path=vid, series_name="Show", season=1, episode=1, release_tags=["WEB-DL"])
    out_srt = tmp_path / "Show.S01E01.1080p.WEB-DL.fr.srt"
    res = _process_single_episode(
        idx=1,
        total_episodes=1,
        meta=meta,
        providers=[_FailIfCalledProvider()],
        lang_spec=normalize_lang("fr"),
        effective_audio_lang="eng",
        out_path=out_srt,
        resolved_cache_dir=cache_dir,
        sync_fn=_mock_sync,
        quiet=True,
    )
    assert res.status == "SUCCESS"
    assert res.candidate_release == "raw-cache"
    assert out_srt.exists()


def test_gpu_batched_minilm_ctc_and_async_prefetch(tmp_path: Path):
    """Verify batched MiniLM embeddings, batched Wav2Vec2 CTC alignment, and async media I/O prefetching."""
    vecs = pixel_perfect.encode_multilingual_texts(
        ["You open the box or Dembe dies.", "Tu ouvres la cellule ou Dembe meurt.", "Bonjour tout le monde."]
    )
    assert vecs is not None
    assert vecs.shape == (3, 384)
    # Cross-lingual FR<->EN semantic similarity should significantly exceed unrelated sentence similarity
    sim_pair = float(vecs[0] @ vecs[1])
    sim_unrel = float(vecs[0] @ vecs[2])
    assert sim_pair > 0.65
    assert sim_pair > sim_unrel + 0.25

    # Generate tiny real video+audio MKV and verify async prefetcher populates and consumes cleanly
    mkv_p = tmp_path / "prefetch_test.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x180:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(mkv_p),
        ],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    fut = pixel_perfect.prefetch_episode_media_async(mkv_p, ref_lang="eng")
    assert fut is not None
    media = fut.result(timeout=15)
    assert media["audio_16k"].size >= 16000
    bundle = pixel_perfect.extract_pixel_reference_bundle(mkv_p, ref_lang="eng")
    assert bundle.duration_s >= 1.0


def test_unc_bridge_normalization_helpers(tmp_path: Path):
    """Verify native WSL2 UNC path detection and normalization helpers for CLI `subsync series`."""
    from subsync.download.unc_bridge import is_wsl_unmounted_unc_path, normalize_unc_string

    assert normalize_unc_string("//192.0.2.10/Media/Séries/Show/") == (
        r"\\192.0.2.10\Media\Séries\Show"
    )
    assert normalize_unc_string(r"\\192.0.2.10\Media\Séries") == r"\\192.0.2.10\Media\Séries"
    assert is_wsl_unmounted_unc_path(tmp_path) is False


def _make_orthogonal_embeddings(n: int, dim: int = 32, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, max(dim, n))).astype(np.float32)
    q, _ = np.linalg.qr(mat.T)
    emb = q[:n, :max(dim, n)].astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    return emb / norms


def test_hough_detects_custom_broadcast_time_compression():
    """Verify _hough_coarse_hypotheses detects arbitrary broadcast speedups (e.g. a=1.0202) across ad breaks."""
    from subsync.synchro import pixel_perfect as pp

    n = 34
    sub_starts = np.linspace(20.0, 680.0, n, dtype=np.float64)
    a_true = 1.02021
    # Inject a +14.0s commercial break halfway through the episode
    breaks = np.where(np.arange(n) >= 17, 14.0, 0.0)
    ref_starts = a_true * sub_starts + 1.50 + breaks

    sub_emb = _make_orthogonal_embeddings(n, dim=64, seed=11)
    ref_emb = sub_emb.copy()
    sub_texts = [f"Unique dialogue line number {i:02d}" for i in range(n)]
    ref_texts = list(sub_texts)

    hyps = pp._hough_coarse_hypotheses(
        sub_starts=sub_starts,
        sub_emb=sub_emb,
        sub_texts=sub_texts,
        ref_starts=ref_starts,
        ref_emb=ref_emb,
        ref_texts=ref_texts,
        max_offset_s=60.0,
        allow_drift=True,
    )
    assert any(abs(a - a_true) < 0.0025 for a, _b in hyps), f"Expected custom slope ~{a_true}, got {hyps}"


def _build_synthetic_audit_fixture(scene_shift_s: float):
    from subsync import compat_pysubs2 as pysubs2
    from subsync.synchro import pixel_perfect as pp

    n = 30
    dur_s = 260.0
    sub_starts = np.asarray([10.0 + 8.0 * i for i in range(n)], dtype=np.float64)
    sub_ends = sub_starts + 2.0
    texts = [f"Synthetic scene line {i:02d} verified" for i in range(n)]
    sub_cues = [(float(sub_starts[i]), float(sub_ends[i]), texts[i], False, False) for i in range(n)]
    valid_events = [
        pysubs2.SSAEvent(start=int(round(sub_starts[i] * 1000)), end=int(round(sub_ends[i] * 1000)), text=texts[i])
        for i in range(n)
    ]

    ref_units = [(float(sub_starts[i]), float(sub_ends[i]), texts[i]) for i in range(n)]
    sub_emb = _make_orthogonal_embeddings(n, dim=48, seed=23)
    ref_emb = sub_emb.copy()

    n_vad = int(round(dur_s * 100)) + 100
    vad_100hz = np.zeros(n_vad, dtype=np.float32)
    for r_s, r_e, _ in ref_units:
        v0 = max(0, int(round(r_s * 100)))
        v1 = min(n_vad, int(round(r_e * 100)))
        vad_100hz[v0:v1] = 1.0

    cue_b = np.zeros(n, dtype=np.float64)
    cue_b[12:22] = scene_shift_s
    out_events = []
    for i in range(n):
        sh_ms = int(round(cue_b[i] * 1000.0))
        out_events.append(
            pysubs2.SSAEvent(
                start=valid_events[i].start + sh_ms,
                end=valid_events[i].end + sh_ms,
                text=texts[i],
            )
        )
    keep_indices = list(range(n))
    return pp, dur_s, valid_events, sub_cues, sub_emb, ref_units, ref_emb, vad_100hz, cue_b, out_events, keep_indices


def test_audit_post_sync_detects_mid_episode_scene_desync():
    """Verify audit_post_sync flags an injected +1.40s mid-episode shifted scene as WARN."""
    pp, dur_s, _valid_evs, sub_cues, sub_emb, ref_units, ref_emb, vad_100hz, cue_b, out_events, keep_indices = (
        _build_synthetic_audit_fixture(scene_shift_s=1.40)
    )
    report = pp.audit_post_sync(
        out_events=out_events,
        keep_indices=keep_indices,
        sub_cues=sub_cues,
        sub_emb=sub_emb,
        ref_units=ref_units,
        ref_emb=ref_emb,
        vad_100hz=vad_100hz,
        speed_a=1.0,
        cue_b=cue_b,
        k_breaks=2,
        duration_s=dur_s,
    )
    assert report.status == "WARN"
    assert report.max_window_abs_err_s >= 1.20
    assert len(report.bad_windows) >= 1


def test_heal_sync_if_needed_stage_b_heals_shifted_scene():
    """Verify _heal_sync_if_needed Stage B surgically realigns a +1.40s locally shifted scene."""
    pp, dur_s, valid_evs, sub_cues, sub_emb, ref_units, ref_emb, vad_100hz, cue_b, out_events, keep_indices = (
        _build_synthetic_audit_fixture(scene_shift_s=1.40)
    )
    n_16k = int(round(dur_s * pp.SAMPLE_RATE_16K))
    n_100 = vad_100hz.size
    bundle = pp.ReferenceBundle(
        ref_path="synthetic.mkv",
        duration_s=dur_s,
        fps=23.976,
        audio_lang="eng",
        audio_16k=np.zeros(n_16k, dtype=np.float32),
        vad_100hz=vad_100hz,
        rms_db_100hz=np.full(n_100, -60.0, dtype=np.float32),
        flux_100hz=np.zeros(n_100, dtype=np.float32),
        ref_intervals=[(u[0], u[1]) for u in ref_units],
        chapters_s=[],
        black_cuts_s=[],
        shot_cuts_s=np.asarray([], dtype=np.float64),
        whisper_segments=[],
        whisper_emb=None,
        embedded_cues=[],
        embedded_lang="",
        embedded_emb=None,
        embedded_valid=False,
        is_synthetic_audio=True,
    )
    good_anchors = [
        pp.SemanticAnchor(
            cue_idx=i,
            sub_start=sub_cues[i][0],
            sub_end=sub_cues[i][1],
            target_start=ref_units[i][0],
            target_end=ref_units[i][1],
            weight=0.9,
            ref_text=ref_units[i][2],
            ctc_ready=False,
        )
        for i in range(len(sub_cues))
        if not (12 <= i <= 21)
    ]

    _a, _ancs, _cb, _kb, _healed_evs, _keep, _refc, audit_after, actions = pp._heal_sync_if_needed(
        valid_events=valid_evs,
        sub_cues=sub_cues,
        sub_emb=sub_emb,
        ref_units=ref_units,
        ref_emb=ref_emb,
        bundle=bundle,
        best_a=1.0,
        best_anchors=good_anchors,
        best_cue_b=cue_b,
        best_k_breaks=2,
        out_events=out_events,
        keep_indices=keep_indices,
        refined_count=0,
        allow_drift=True,
        max_offset_s=120.0,
    )
    assert audit_after.status == "OK"
    assert audit_after.max_window_abs_err_s < 0.25
    assert any("recalage local" in act for act in actions), f"Expected Stage B repair action, got {actions}"


def test_raw_cache_audit_warn_rejects_cache_and_falls_back_to_online(tmp_path: Path):
    """If cached raw SRT triggers audit_status='WARN', _process_single_episode falls back to online providers."""
    from subsync.download.pipeline import _process_single_episode
    from subsync.download.provider import SubtitleCandidate, normalize_lang

    vid = tmp_path / "Show.S01E02.1080p.WEB-DL.mkv"
    vid.write_bytes(b"00")
    cache_dir = tmp_path / "cache"
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True)
    cached_raw = raw_dir / "Show.S01E02.1080p.WEB-DL.fr.raw.srt"
    cached_raw.write_text("1\n00:00:02,000 --> 00:00:04,000\nMAUVAIS CACHE\n", encoding="utf-8")

    online_calls = []

    class _OnlineFallbackProvider(SubtitleProvider):
        name = "MockOnline"

        def search_subtitles(self, meta, lang):
            online_calls.append("search")
            return [
                SubtitleCandidate(
                    provider_name="MockOnline",
                    series_name=meta.series_name,
                    season=meta.season,
                    episode=meta.episode,
                    language=lang,
                    release_version="HDTV.Good",
                    download_url="mock://good.srt",
                )
            ]

        def download_subtitle(self, cand):
            online_calls.append("download")
            return b"1\n00:00:02,000 --> 00:00:04,000\nBON ONLINE\n"

    def _mock_sync(sub_path, ref_path, out_path, **kw):
        txt = Path(sub_path).read_text(encoding="utf-8")
        Path(out_path).write_text(txt, encoding="utf-8")
        if "MAUVAIS CACHE" in txt:
            return {
                "offset_seconds": 0.0,
                "speed_factor": 1.0,
                "correlation_score": 0.91,
                "window_spread_s": 0.10,
                "window_offsets": [(2.0, 4.0, 0.0, 0.91)],
                "audit": {
                    "status": "WARN",
                    "max_window_abs_err_s": 1.80,
                    "worst_window_time_s": 1820.0,
                    "worst_window_signed_err_s": 1.80,
                    "staircase_pathology": False,
                    "healed_actions": [],
                    "note": "WARN (+1.80s @ 30:20)",
                },
            }
        return {
            "offset_seconds": 0.05,
            "speed_factor": 1.0,
            "correlation_score": 0.95,
            "window_spread_s": 0.05,
            "window_offsets": [(2.0, 4.0, 0.05, 0.95)],
            "audit": {
                "status": "OK",
                "max_window_abs_err_s": 0.08,
                "worst_window_time_s": 2.0,
                "worst_window_signed_err_s": 0.08,
                "staircase_pathology": False,
                "healed_actions": [],
                "note": "OK (max 0.08s)",
            },
        }

    meta = SeriesEpisodeMetadata(video_path=vid, series_name="Show", season=1, episode=2, release_tags=["WEB-DL"])
    out_srt = tmp_path / "Show.S01E02.1080p.WEB-DL.fr.srt"
    res = _process_single_episode(
        idx=1,
        total_episodes=1,
        meta=meta,
        providers=[_OnlineFallbackProvider()],
        lang_spec=normalize_lang("fr"),
        effective_audio_lang="eng",
        out_path=out_srt,
        resolved_cache_dir=cache_dir,
        sync_fn=_mock_sync,
        quiet=True,
    )
    assert online_calls == ["search", "download"]
    assert res.status == "SUCCESS"
    assert res.provider_name == "MockOnline"
    assert res.candidate_release == "HDTV.Good"
    assert res.audit_status == "OK"
    assert "BON ONLINE" in out_srt.read_text(encoding="utf-8")


def test_per_act_affine_potts_solves_partial_broadcast_compression():
    """Verify per-act affine L0-Potts collapses partial NBC speedup staircases (Act1-2 ~1.0145, Act3 ~1.000)."""
    from subsync.synchro import pixel_perfect as pp

    n = 120
    sub_cues = []
    anchors = []
    true_targets = []
    for i in range(n):
        s_s = 10.0 + 20.0 * i
        s_e = s_s + 2.0
        txt = f"Line {i:03d} spoken"
        sub_cues.append((s_s, s_e, txt, False, False))
        if i < 40:
            t_target = 1.0145 * s_s - 34.0
        elif i < 80:
            t_target = 1.0145 * s_s - 30.0  # +4.0s commercial cut between cues 39 & 40
        else:
            t_target = 1.0000 * s_s - 19.5  # Second half at exact 1.000 speed
        true_targets.append(t_target)
        anchors.append(
            pp.SemanticAnchor(
                cue_idx=i,
                sub_start=s_s,
                sub_end=s_e,
                target_start=t_target,
                target_end=t_target + 2.0,
                weight=0.95,
                ref_text=txt,
                ctc_ready=False,
            )
        )

    _b_const, k_const = pp._solve_l0_potts_offsets(
        a=1.0,
        sub_cues=sub_cues,
        anchors=anchors,
        chapters_s=[],
        black_cuts_s=[],
        allow_act_affine=False,
    )
    assert k_const >= 8, f"Expected piecewise-constant staircase >= 8 breaks, got {k_const}"

    b_aff, k_aff, (_splits, used_aff) = pp._solve_l0_potts_offsets(
        a=1.0,
        sub_cues=sub_cues,
        anchors=anchors,
        chapters_s=[],
        black_cuts_s=[],
        allow_act_affine=True,
        return_meta=True,
    )
    assert used_aff is True
    assert k_aff <= 3, f"Expected per-act affine DP to collapse breaks <= 3, got {k_aff}"
    max_err = max(abs((sub_cues[i][0] + b_aff[i]) - true_targets[i]) for i in range(n))
    assert max_err < 0.10, f"Expected <0.10s max residual across all 120 cues, got {max_err:.3f}s"


def test_l0_potts_rejects_non_causal_recap_time_jump():
    """Verify causal DP rejects backward recap jumps (+490s -> -27s) that would crush Act 1."""
    from subsync.synchro import pixel_perfect as pp

    sub_cues = [
        (2.0, 4.0, "Previously recap line 1.", False, False),
        (10.0, 12.0, "Previously recap line 2.", False, False),
    ]
    anchors = [
        pp.SemanticAnchor(cue_idx=0, sub_start=2.0, sub_end=4.0, target_start=492.0, target_end=494.0, weight=0.95, ref_text="Previously recap 1"),
        pp.SemanticAnchor(cue_idx=1, sub_start=10.0, sub_end=12.0, target_start=500.0, target_end=502.0, weight=0.95, ref_text="Previously recap 2"),
    ]
    for k in range(30):
        s_s = 40.0 + k * 5.0
        s_e = s_s + 2.5
        cue_i = 2 + k
        sub_cues.append((s_s, s_e, f"Episode dialogue line {k}.", False, False))
        t_s = s_s - 27.0
        anchors.append(
            pp.SemanticAnchor(cue_idx=cue_i, sub_start=s_s, sub_end=s_e, target_start=t_s, target_end=t_s + 2.5, weight=0.95, ref_text=f"Episode dialogue line {k}.")
        )

    cue_b, k_br = pp._solve_l0_potts_offsets(
        a=1.0,
        sub_cues=sub_cues,
        anchors=anchors,
        chapters_s=[],
        black_cuts_s=[],
        allow_act_affine=True,
    )
    assert k_br == 0
    assert all(abs(cue_b[i] - (-27.0)) < 0.25 for i in range(len(sub_cues)))


def test_stage_b_rejects_mid_dialogue_collision_and_partial_outliers():
    """Verify Stage B never injects a bogus +2s/+3s plateau on tight dialogue gaps or partial outlier matches."""
    from subsync import compat_pysubs2 as pysubs2

    pp, dur_s, valid_evs, sub_cues, sub_emb, ref_units, ref_emb, vad_100hz, cue_b, out_events, keep_indices = (
        _build_synthetic_audit_fixture(scene_shift_s=0.0)
    )
    # Inject 3 false -3.2s reference mismatches inside an otherwise 0.00s-synced scene (cues 12..19)
    # with tight dialogue spacing so Stage B must refuse to shift the whole scene by +3.2s.
    corrupted_refs = list(ref_units)
    for bad_i in (13, 15, 17):
        r_s, r_e, r_t = corrupted_refs[bad_i]
        corrupted_refs[bad_i] = (r_s + 3.2, r_e + 3.2, r_t)
    # Also shrink the gap right after cue 17 to 0.12s (continuous speech)
    s17, e17, t17, is_sg, is_sd = sub_cues[17]
    s18 = sub_cues[18][0]
    sub_cues[17] = (s17, s18 - 0.12, t17, is_sg, is_sd)
    valid_evs[17] = pysubs2.SSAEvent(start=int(round(s17 * 1000)), end=int(round((s18 - 0.12) * 1000)), text=t17)
    out_events[17] = pysubs2.SSAEvent(start=int(round(s17 * 1000)), end=int(round((s18 - 0.12) * 1000)), text=t17)

    n_16k = int(round(dur_s * pp.SAMPLE_RATE_16K))
    n_100 = vad_100hz.size
    bundle = pp.ReferenceBundle(
        ref_path="synthetic_stage_b.mkv",
        duration_s=dur_s,
        fps=23.976,
        audio_lang="eng",
        audio_16k=np.zeros(n_16k, dtype=np.float32),
        vad_100hz=vad_100hz,
        rms_db_100hz=np.full(n_100, -60.0, dtype=np.float32),
        flux_100hz=np.zeros(n_100, dtype=np.float32),
        ref_intervals=[(u[0], u[1]) for u in corrupted_refs],
        chapters_s=[],
        black_cuts_s=[],
        shot_cuts_s=np.asarray([], dtype=np.float64),
        whisper_segments=[],
        whisper_emb=None,
        embedded_cues=[],
        embedded_lang="en",
        embedded_emb=None,
        embedded_valid=False,
        is_synthetic_audio=False,
    )
    anchors = [
        pp.SemanticAnchor(
            cue_idx=i,
            sub_start=sub_cues[i][0],
            sub_end=sub_cues[i][1],
            target_start=corrupted_refs[i][0],
            target_end=corrupted_refs[i][1],
            weight=0.95,
            ref_text=corrupted_refs[i][2],
            ctc_ready=False,
        )
        for i in range(len(sub_cues))
    ]
    _, _, new_b, _, _, _, _, _rep, actions = pp._heal_sync_if_needed(
        valid_events=valid_evs,
        sub_cues=sub_cues,
        sub_emb=sub_emb,
        ref_units=corrupted_refs,
        ref_emb=ref_emb,
        bundle=bundle,
        best_a=1.0,
        best_anchors=anchors,
        best_cue_b=cue_b,
        best_k_breaks=0,
        out_events=out_events,
        keep_indices=keep_indices,
        refined_count=0,
        allow_drift=False,
        max_offset_s=30.0,
    )
    assert not any("recalage local" in a for a in actions), f"Stage B should not have shifted mixed scene: {actions}"
    assert np.allclose(new_b, 0.0, atol=0.05)


