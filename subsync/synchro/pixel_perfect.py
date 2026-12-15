"""Pixel-Perfect Multi-Modal Subtitle Synchronization Engine.

Combines:
1. Container intelligence (ffprobe audio language selection, Matroska chapters,
   embedded subtitle semantic compass with zero blind trust on timing, and
   fast video shot-cut / black-fade detection).
2. Full-band 16 kHz vocal-focused audio extraction (0.75*FC + 0.15*FL + 0.15*FR,
   70 Hz highpass, preserving male pitch and 4-8 kHz sibilant/plosive attacks)
   + native 16 kHz Silero VAD + high-frequency spectral onset flux.
3. Full-episode GPU multilingual transcription (`faster-whisper large-v3-turbo`
   FP16 via `BatchedInferencePipeline`, automatic CPU fallback).
4. Universal cross-lingual semantic matching (`paraphrase-multilingual-MiniLM-L12-v2`
   ONNX 384-D embeddings + proper-noun/number cognates) — zero hardcoded lexicon.
5. Physically constrained L0/BIC Potts global change-point solver (distinguishing
   continuous BluRay/WEB-DL masters with 0 internal wobble from HDTV commercial cuts).
6. Confidence-gated `Wav2Vec2` CTC forced alignment on 16 kHz audio (`±15 ms` phoneme
   onset precision, `-85 ms` visual anticipation lead, sign/title protection, and
   camera shot-cut snapping).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Prevent Rust `tokenizers` Rayon threadpool from deadlocking with PyTorch/OpenMP/CUDA threads
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CT2_CUDA_ALLOCATOR", "cub_caching")
os.environ.setdefault("CT2_CUDA_CACHING_ALLOCATOR_CONFIG", "4,3,10,268435456")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np

from subsync import compat_pysubs2 as pysubs2
from subsync.synchro import aligner, encdetect, gpu_accel, vad

logger = logging.getLogger(__name__)

SAMPLE_RATE_16K = 16000
FRAME_HZ = 100
EDITORIAL_PREROLL_S = 0.095  # ~2.3 video frames at 23.976 fps before first phoneme

_LANG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "en": ("en", "eng", "english"),
    "eng": ("en", "eng", "english"),
    "fr": ("fr", "fre", "fra", "french"),
    "fre": ("fr", "fre", "fra", "french"),
    "fra": ("fr", "fre", "fra", "french"),
    "es": ("es", "spa", "spanish"),
    "spa": ("es", "spa", "spanish"),
    "de": ("de", "ger", "deu", "german"),
    "deu": ("de", "ger", "deu", "german"),
    "it": ("it", "ita", "italian"),
    "pt": ("pt", "por", "portuguese"),
    "ja": ("ja", "jpn", "japanese"),
    "jpn": ("ja", "jpn", "japanese"),
    "ko": ("ko", "kor", "korean"),
    "kor": ("ko", "kor", "korean"),
}

_RECAP_RE = re.compile(
    r"\b(previously\s+on|pr[eé]c[eé]demment\s+dans|pr[eé]c[eé]demment\b|anteriormente\s+en|bisher\s+bei)\b",
    re.I,
)
_CREDITS_NOISE_RE = re.compile(
    r"(sous-titres\.eu|addic7ed\.com|opensubtitles|subsynchro|u-sub\.net|forom\.com|subdl\.com|yify"
    r"|\b(?:synchro|synchronis[eé]|resync|resynchro|traduit|traduction)\s*(?:et\s+correction\s*)?(?:par|by|&|:|-)\s*\S"
    r"|\bsous-titres\s*(?:traduits\s*par\s*:?|:)\s*\S?"
    r"|\bsync\s*&\s*correction\b)",
    re.I,
)
_DOSSIER_SIGN_RE = re.compile(r"^\s*\(?\s*N[°ºo.]?\s*\d{1,4}\s*\)?\s*$", re.I)
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")
_SDH_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_POS_TAG_RE = re.compile(r"\{\\an[1-9]\}")


@dataclass
class TranscribedWord:
    start: float
    end: float
    word: str
    prob: float


@dataclass
class TranscribedSegment:
    start: float
    end: float
    text: str
    clean_text: str
    lang: str
    words: List[TranscribedWord] = field(default_factory=list)
    no_speech_prob: float = 0.0


@dataclass
class EmbeddedCue:
    start: float
    end: float
    text: str
    clean_text: str
    is_sign: bool = False
    is_sdh: bool = False
    refined_start: Optional[float] = None
    refined_end: Optional[float] = None
    ctc_conf: float = 0.0


@dataclass
class ReferenceBundle:
    ref_path: str
    duration_s: float
    fps: float
    audio_lang: str
    audio_16k: np.ndarray
    vad_100hz: np.ndarray
    rms_db_100hz: np.ndarray
    flux_100hz: np.ndarray
    ref_intervals: List[Tuple[float, float]]
    chapters_s: List[float]
    black_cuts_s: List[float]
    shot_cuts_s: np.ndarray
    whisper_segments: List[TranscribedSegment]
    whisper_emb: Optional[np.ndarray]
    embedded_cues: List[EmbeddedCue]
    embedded_lang: str
    embedded_emb: Optional[np.ndarray]
    embedded_valid: bool = False
    is_synthetic_audio: bool = False


def _repo_models_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        cand = parent / ".ai_models"
        if cand.is_dir():
            return cand
    return here.parent.parent.parent / ".ai_models"


def _strip_tags(text: str) -> str:
    t = (text or "").replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    return _TAG_RE.sub("", t).strip()


def _clean_spoken_text(text: str) -> str:
    t = (text or "").replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    t = _TAG_RE.sub(" ", t)
    t = _SDH_BRACKET_RE.sub(" ", t)
    t = t.replace("♪", " ").replace("#", " ")
    # Remove leading speaker labels like "WATSON:" or "- "
    t = re.sub(r"(?m)^\s*-\s*", " ", t)
    t = re.sub(r"\b[A-ZÉÈÊÀÂÔÛÎÏÇ]{2,20}\s*:\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _is_visual_sign(raw_text: str) -> bool:
    if not raw_text:
        return False
    plain = _strip_tags(raw_text).strip()
    if _DOSSIER_SIGN_RE.match(plain):
        return True
    if _POS_TAG_RE.search(raw_text):
        # Explicit positioning tag {\an8} without conversational hyphen/sentence punctuation
        letters = [c for c in plain if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) >= 0.75:
            return True
    plain_no_sdh = _SDH_BRACKET_RE.sub("", plain).strip()
    if not plain_no_sdh or "♪" in plain:
        return False
    letters = [c for c in plain_no_sdh if c.isalpha()]
    if len(letters) < 4:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / float(len(letters))
    if upper_ratio >= 0.88 and not re.search(r"[?!]", plain_no_sdh):
        # All-caps banner/location/title card (e.g. "SAISIE D'UN LABO DE METH", "TROIS SEMAINES AUPARAVANT")
        return True
    return False


def _extract_cognate_tokens(text: str) -> Tuple[set, set]:
    norm = unicodedata.normalize("NFKD", text or "")
    ascii_t = "".join(c for c in norm if not unicodedata.combining(c)).lower()
    nums = set(re.findall(r"\b\d+\b", ascii_t))
    words = set(w for w in re.findall(r"[a-z]{4,}", ascii_t))
    return words, nums


def _cognate_bonus(text_a: str, text_b: str) -> float:
    wa, na = _extract_cognate_tokens(text_a)
    wb, nb = _extract_cognate_tokens(text_b)
    bonus = 0.0
    if na and nb and (na & nb):
        bonus += 0.14
    if wa and wb:
        # Prefix-5 stem match captures names & Indo-European cognates (police/policia, docteur/doctor, walter, sherlock)
        stems_a = {w[:5] for w in wa}
        stems_b = {w[:5] for w in wb}
        inter = stems_a & stems_b
        if inter:
            bonus += min(0.18, 0.07 * len(inter))
    if ("?" in (text_a or "")) and ("?" in (text_b or "")):
        bonus += 0.04
    return bonus


class _PixelModelHub:
    _lock = threading.Lock()
    _whisper_pipe = None
    _whisper_model = None
    _whisper_is_cuda = False
    _silero_sess = None
    _minilm_sess = None
    _minilm_gpu: Optional[gpu_accel.CudaMiniLMEncoder] = None
    _minilm_tok = None
    _w2v_sess = None
    _w2v_gpu: Optional[gpu_accel.CudaWav2Vec2CTC] = None
    _w2v_vocab: Optional[Dict[str, int]] = None

    @classmethod
    def get_silero(cls):
        if cls._silero_sess is not None:
            return cls._silero_sess
        with cls._lock:
            if cls._silero_sess is not None:
                return cls._silero_sess
            import onnxruntime as ort

            p = _repo_models_dir() / "silero_vad.onnx"
            if not p.is_file():
                return None
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            cls._silero_sess = ort.InferenceSession(
                str(p), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            return cls._silero_sess

    @classmethod
    def get_whisper(cls):
        if cls._whisper_pipe is not None:
            return cls._whisper_pipe, cls._whisper_model, cls._whisper_is_cuda
        with cls._lock:
            if cls._whisper_pipe is not None:
                return cls._whisper_pipe, cls._whisper_model, cls._whisper_is_cuda
            from faster_whisper import BatchedInferencePipeline, WhisperModel
            import ctranslate2

            dl_root = str(_repo_models_dir() / "whisper")
            os.makedirs(dl_root, exist_ok=True)
            has_cuda = False
            try:
                has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False

            if has_cuda:
                try:
                    m = WhisperModel(
                        "large-v3-turbo",
                        device="cuda",
                        compute_type="float16",
                        download_root=dl_root,
                    )
                    cls._whisper_model = m
                    cls._whisper_pipe = BatchedInferencePipeline(model=m)
                    cls._whisper_is_cuda = True
                    logger.info("Loaded faster-whisper large-v3-turbo on CUDA FP16")
                    return cls._whisper_pipe, cls._whisper_model, True
                except Exception as exc:
                    logger.warning("CUDA Whisper load failed (%s), falling back to CPU", exc)

            threads = min(16, max(4, os.cpu_count() or 4))
            for m_name in ("large-v3-turbo", "tiny.en"):
                try:
                    m = WhisperModel(
                        m_name,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=threads,
                        download_root=dl_root,
                    )
                    cls._whisper_model = m
                    cls._whisper_pipe = BatchedInferencePipeline(model=m)
                    cls._whisper_is_cuda = False
                    return cls._whisper_pipe, cls._whisper_model, False
                except Exception:
                    continue
            return None, None, False

    @classmethod
    def get_minilm(cls):
        if (cls._minilm_gpu is not None or cls._minilm_sess is not None) and cls._minilm_tok is not None:
            return cls._minilm_sess, cls._minilm_tok
        with cls._lock:
            if (cls._minilm_gpu is not None or cls._minilm_sess is not None) and cls._minilm_tok is not None:
                return cls._minilm_sess, cls._minilm_tok
            from tokenizers import Tokenizer

            base = _repo_models_dir() / "minilm_multilingual"
            tok_p = base / "tokenizer.json"
            onnx_p = base / "onnx" / "model.onnx"
            if not (tok_p.is_file() and onnx_p.is_file()):
                return None, None
            tok = Tokenizer.from_file(str(tok_p))
            tok.enable_padding(pad_id=1, pad_token="<pad>")
            tok.enable_truncation(max_length=128)
            cls._minilm_tok = tok

            if gpu_accel.has_torch_cuda():
                try:
                    cls._minilm_gpu = gpu_accel.CudaMiniLMEncoder(onnx_p)
                    logger.info("Loaded MiniLM-L12 multilingual encoder on CUDA GPU")
                    return None, tok
                except Exception as exc:
                    logger.warning("CUDA MiniLM load failed (%s), falling back to CPU ONNX", exc)

            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(8, max(4, os.cpu_count() or 4))
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            cls._minilm_sess = sess
            return sess, tok

    @classmethod
    def get_wav2vec2(cls):
        if (cls._w2v_gpu is not None or cls._w2v_sess is not None) and cls._w2v_vocab is not None:
            return cls._w2v_sess, cls._w2v_vocab
        with cls._lock:
            if (cls._w2v_gpu is not None or cls._w2v_sess is not None) and cls._w2v_vocab is not None:
                return cls._w2v_sess, cls._w2v_vocab

            base = _repo_models_dir() / "wav2vec2_ctc"
            vocab_p = base / "vocab.json"
            onnx_p = base / "onnx" / "model.onnx"
            if not (vocab_p.is_file() and onnx_p.is_file()):
                return None, None
            with open(vocab_p, "r", encoding="utf-8") as f:
                vocab = json.load(f)
            cls._w2v_vocab = vocab

            if gpu_accel.has_torch_cuda():
                try:
                    cls._w2v_gpu = gpu_accel.CudaWav2Vec2CTC(onnx_p)
                    logger.info("Loaded Wav2Vec2-CTC forced aligner on CUDA GPU")
                    return None, vocab
                except Exception as exc:
                    logger.warning("CUDA Wav2Vec2 load failed (%s), falling back to CPU ONNX", exc)

            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            cls._w2v_sess = sess
            return sess, vocab


def has_cuda_accelerator() -> bool:
    """Return True if a CUDA GPU is available for Pixel-Perfect acceleration."""
    return gpu_accel.has_torch_cuda()


def encode_multilingual_texts(texts: Sequence[str], batch_size: int = 256) -> Optional[np.ndarray]:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    sess, tok = _PixelModelHub.get_minilm()
    gpu_enc = _PixelModelHub._minilm_gpu
    if tok is None or (gpu_enc is None and sess is None):
        return None

    out_vecs = np.zeros((len(texts), 384), dtype=np.float32)
    clean_inputs = [t if t and t.strip() else "." for t in texts]

    if gpu_enc is not None:
        for start in range(0, len(clean_inputs), batch_size):
            chunk = clean_inputs[start : start + batch_size]
            enc = tok.encode_batch(chunk)
            ids = np.asarray([e.ids for e in enc], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
            out_vecs[start : start + len(chunk)] = gpu_enc.encode_pooled_normalized(ids, mask)
        return out_vecs

    need_type_ids = any(inp.name == "token_type_ids" for inp in sess.get_inputs())
    cpu_bs = min(batch_size, 128)
    for start in range(0, len(clean_inputs), cpu_bs):
        chunk = clean_inputs[start : start + cpu_bs]
        enc = tok.encode_batch(chunk)
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if need_type_ids:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = sess.run(None, feed)[0]  # (B, L, 384)
        m_f = mask[:, :, None].astype(np.float32)
        pooled = (hidden * m_f).sum(axis=1) / np.maximum(1e-9, m_f.sum(axis=1))
        norms = np.maximum(1e-9, np.linalg.norm(pooled, axis=1, keepdims=True))
        out_vecs[start : start + len(chunk)] = pooled / norms
    return out_vecs


def _probe_container_full(path: str) -> Dict[str, Any]:
    ffprobe_bin = vad.find_binary("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_chapters",
        path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return {}
    try:
        return json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except Exception:
        return {}


def _select_best_audio_stream(
    streams: Sequence[Dict[str, Any]],
    ref_lang: Optional[str],
    explicit_stream: Optional[int],
) -> Optional[Dict[str, Any]]:
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        return None
    if explicit_stream is not None:
        for s in audio_streams:
            if int(s.get("index", -1)) == int(explicit_stream):
                return s

    wanted = set()
    if ref_lang:
        rl = ref_lang.strip().lower()
        wanted.update(_LANG_ALIASES.get(rl, (rl,)))

    def _score_audio(s: Dict[str, Any]) -> Tuple[int, int, int]:
        tags = s.get("tags") or {}
        lang = str(tags.get("language") or "").strip().lower()
        title = str(tags.get("title") or "").strip().lower()
        is_commentary = int(any(k in title for k in ("commentary", "description", "narration")))
        lang_match = 0
        if wanted:
            if lang in wanted or any(lang.startswith(w) for w in wanted):
                lang_match = 2
            elif not lang or lang == "und":
                lang_match = 1
        else:
            lang_match = 1
        ch = int(s.get("channels") or 2)
        return (lang_match, -is_commentary, ch)

    return max(audio_streams, key=_score_audio)


def _select_best_embedded_sub_stream(
    streams: Sequence[Dict[str, Any]],
    audio_lang: Optional[str],
) -> Optional[Dict[str, Any]]:
    text_codecs = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
    sub_streams = [
        s
        for s in streams
        if s.get("codec_type") == "subtitle"
        and str(s.get("codec_name") or "").lower() in text_codecs
    ]
    if not sub_streams:
        return None

    wanted = set()
    if audio_lang:
        al = audio_lang.strip().lower()
        wanted.update(_LANG_ALIASES.get(al, (al,)))

    def _score_sub(s: Dict[str, Any]) -> Tuple[int, int, int]:
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        lang = str(tags.get("language") or "").strip().lower()
        title = str(tags.get("title") or "").strip().lower()
        is_forced = int(bool(disp.get("forced")) or "forced" in title)
        if is_forced:
            return (-10, 0, 0)
        is_sdh = int(
            bool(disp.get("hearing_impaired"))
            or any(k in title for k in ("sdh", "hi", "cc", "hearing"))
        )
        lang_match = 1
        if wanted:
            lang_match = 2 if (lang in wanted or any(lang.startswith(w) for w in wanted)) else 0
        # Prefer Clean dialogue over HI/SDH when both exist (e.g. Breaking Bad 0:s:1 over 0:s:0)
        return (lang_match, -is_sdh, -int(s.get("index", 0)))

    best = max(sub_streams, key=_score_sub)
    tags = best.get("tags") or {}
    disp = best.get("disposition") or {}
    if bool(disp.get("forced")) or "forced" in str(tags.get("title") or "").lower():
        return None
    return best


def _extract_packet_keyframe_cuts(path: str) -> np.ndarray:
    """Read container video keyframe (IDR/scene-cut) timestamps via ffprobe packet headers (~0.3-1.2s, 0 pixel decode)."""
    ffprobe_bin = vad.find_binary("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
        path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=45)
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros(0, dtype=np.float64)
        cuts: List[float] = []
        last_t = -10.0
        for line in proc.stdout.decode("utf-8", errors="ignore").splitlines():
            if ",K" in line:
                pts_str = line.split(",", 1)[0].strip()
                if pts_str and pts_str != "N/A":
                    try:
                        t_val = float(pts_str)
                        if t_val >= 0.0 and (t_val - last_t) >= 0.25:
                            cuts.append(t_val)
                            last_t = t_val
                    except ValueError:
                        pass
        return np.asarray(cuts, dtype=np.float64) if cuts else np.zeros(0, dtype=np.float64)
    except Exception:
        return np.zeros(0, dtype=np.float64)


def _select_fast_tmp_dir() -> Optional[str]:
    """Use `/dev/shm` RAM disk when plenty of space is free to avoid SSD/VHDX write amplification."""
    try:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            if shutil.disk_usage("/dev/shm").free >= 2 * (1024 ** 3):
                return "/dev/shm"
    except Exception:
        pass
    return None


def _extract_audio_and_video_cuts_single_pass(
    path: str,
    audio_stream_idx: Optional[int],
    channels: int,
    has_video: bool,
    fps: float,
    video_height: int = 1080,
    duration_s: float = 0.0,
    sub_stream_idx: Optional[int] = None,
) -> Tuple[np.ndarray, List[float], np.ndarray, Any]:
    """Extract 16 kHz vocal-focused PCM, embedded text subtitles, and scene cuts in ONE single I/O pass.

    For full-length episodes (`duration_s >= 90s`), avoids decoding 62,000+ 1080p 10-bit HEVC frames on CPU
    (~85-95s saved per episode!) by demuxing audio + embedded subtitles in one `-vn` pass and reading
    hardware encoder scene-cut keyframes directly from container packet headers via `ffprobe`.
    """
    ffmpeg_bin = vad.find_binary("ffmpeg")
    eff_fps = fps if 15.0 <= fps <= 65.0 else 23.976
    decode_full_luma = (
        has_video
        and (
            os.environ.get("SUBSYNC_FULL_VIDEO_LUMA", "0") == "1"
            or (0.0 < duration_s < 90.0)
        )
    )

    raw_emb_subs = None
    with tempfile.TemporaryDirectory(prefix="subsync_pp_", dir=_select_fast_tmp_dir()) as tmpd:
        pcm_path = os.path.join(tmpd, "audio16k.pcm")
        gray_path = os.path.join(tmpd, "luma32x18.raw")
        emb_srt_path = os.path.join(tmpd, "embedded.srt")

        if channels >= 6:
            af = "pan=mono|c0=0.75*FC+0.15*FL+0.15*FR,highpass=f=70"
        else:
            af = "highpass=f=70"

        def _build_ffmpeg_cmd(use_nvdec: bool, include_sub: bool) -> List[str]:
            c = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin"]
            if decode_full_luma and use_nvdec:
                c.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])
            else:
                c.extend(["-threads", str(min(12, max(4, (os.cpu_count() or 8) // 2)))])
            c.extend(["-i", path])
            if not decode_full_luma:
                c.append("-vn")

            if audio_stream_idx is not None:
                c.extend(["-map", f"0:{audio_stream_idx}"])
            else:
                c.extend(["-map", "0:a:0"])
            if channels < 6:
                c.extend(["-ac", "1"])
            c.extend(["-af", af, "-ar", str(SAMPLE_RATE_16K), "-f", "s16le", pcm_path, "-y"])

            if include_sub and sub_stream_idx is not None:
                c.extend(["-map", f"0:{int(sub_stream_idx)}", "-f", "srt", emb_srt_path, "-y"])

            if decode_full_luma:
                vf_expr = (
                    "scale_cuda=32:18:format=nv12,hwdownload,format=nv12"
                    if use_nvdec
                    else "scale=32:18:flags=fast_bilinear"
                )
                c.extend(
                    [
                        "-map",
                        "0:v:0",
                        "-vf",
                        vf_expr,
                        "-pix_fmt",
                        "gray",
                        "-f",
                        "rawvideo",
                        gray_path,
                        "-y",
                    ]
                )
            return c

        try_nvdec = (
            os.environ.get("SUBSYNC_FFMPEG_NVDEC", "0") == "1"
            and decode_full_luma
            and video_height >= 360
            and gpu_accel.has_ffmpeg_cuda_scale(ffmpeg_bin)
        )
        proc = subprocess.run(
            _build_ffmpeg_cmd(use_nvdec=try_nvdec, include_sub=(sub_stream_idx is not None)),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        # Fallback without embedded sub mapping if an exotic bitmap/PGS subtitle stream rejected `-f srt`
        if proc.returncode != 0 and sub_stream_idx is not None and (
            not os.path.isfile(pcm_path) or os.path.getsize(pcm_path) == 0
        ):
            proc = subprocess.run(
                _build_ffmpeg_cmd(use_nvdec=try_nvdec, include_sub=False),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
        # Transparent fallback to CPU decode if NVDEC rejected an exotic video profile/codec
        if try_nvdec and (
            proc.returncode != 0
            or not os.path.isfile(gray_path)
            or os.path.getsize(gray_path) < 576 * 10
        ):
            subprocess.run(
                _build_ffmpeg_cmd(use_nvdec=False, include_sub=False),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

        if sub_stream_idx is not None and os.path.isfile(emb_srt_path) and os.path.getsize(emb_srt_path) > 0:
            try:
                import pysubs2
                raw_emb_subs = pysubs2.SSAFile.load(emb_srt_path)
            except Exception:
                raw_emb_subs = None

        audio_f32 = np.zeros(0, dtype=np.float32)
        if os.path.isfile(pcm_path) and os.path.getsize(pcm_path) > 0:
            raw_i16 = np.fromfile(pcm_path, dtype=np.int16)
            audio_f32 = raw_i16.astype(np.float32) / 32768.0

        # Fallback if 5.1 FC mix failed or was near-silent
        if (audio_f32.size == 0 or float(np.max(np.abs(audio_f32))) < 0.002) and channels >= 6:
            cmd_fb = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                path,
                "-map",
                f"0:{audio_stream_idx}" if audio_stream_idx is not None else "0:a:0",
                "-ac",
                "1",
                "-af",
                "highpass=f=70",
                "-ar",
                str(SAMPLE_RATE_16K),
                "-f",
                "s16le",
                pcm_path,
                "-y",
            ]
            subprocess.run(cmd_fb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if os.path.isfile(pcm_path) and os.path.getsize(pcm_path) > 0:
                audio_f32 = np.fromfile(pcm_path, dtype=np.int16).astype(np.float32) / 32768.0

        black_cuts: List[float] = []
        shot_cuts = np.zeros(0, dtype=np.float64)
        if has_video and os.path.isfile(gray_path) and os.path.getsize(gray_path) >= 576 * 10:
            raw_v = np.fromfile(gray_path, dtype=np.uint8)
            n_frames = raw_v.size // 576
            frames = raw_v[: n_frames * 576].reshape(n_frames, 576).astype(np.float32)
            mean_luma = frames.mean(axis=1)
            std_luma = frames.std(axis=1)

            # 1. Black-fade intervals (commercial break / act boundary markers)
            is_black = (mean_luma < 18.5) & (std_luma < 7.0)
            in_run = False
            run_s = 0
            for idx_f, b_val in enumerate(is_black):
                if b_val and not in_run:
                    in_run = True
                    run_s = idx_f
                elif not b_val and in_run:
                    in_run = False
                    if idx_f - run_s >= max(3, int(round(0.18 * eff_fps))):
                        mid_f = 0.5 * (run_s + idx_f)
                        black_cuts.append(mid_f / eff_fps)

            # 2. Hard camera shot cuts (frame-to-frame SAD spike over local baseline)
            diffs = np.mean(np.abs(frames[1:] - frames[:-1]), axis=1)
            if diffs.size > 20:
                # Local median filter approximation via strided window max/percentile
                cut_mask = (diffs >= 16.0) & (diffs[1:] if False else True)
                cut_indices = []
                last_c = -10
                for k in range(2, diffs.size - 2):
                    if diffs[k] >= 14.5 and k - last_c >= 6:
                        local_bg = 0.25 * (diffs[k - 2] + diffs[k - 1] + diffs[k + 1] + diffs[k + 2])
                        if diffs[k] > max(14.5, local_bg * 2.6):
                            cut_indices.append(k + 1)
                            last_c = k
                if cut_indices:
                    shot_cuts = np.asarray(cut_indices, dtype=np.float64) / eff_fps
        elif has_video and not decode_full_luma:
            shot_cuts = _extract_packet_keyframe_cuts(path)

    return audio_f32, black_cuts, shot_cuts, raw_emb_subs


def _compute_16k_vad_and_acoustic_features(
    audio_16k: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[float, float]]]:
    """Compute 100 Hz Silero VAD (native 16 kHz), dBFS RMS, and high-frequency onset flux."""
    if audio_16k.size < 1600:
        z = np.zeros(max(1, audio_16k.size // 160), dtype=np.float32)
        return z, z - 80.0, z, []

    n_100 = audio_16k.size // 160
    trimmed = audio_16k[: n_100 * 160].reshape(n_100, 160)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    rms_db = (20.0 * np.log10(rms + 1e-7)).astype(np.float32)

    # First-difference high-frequency emphasis approximates 2.5-8 kHz sibilant/consonant energy!
    hf_sig = np.diff(audio_16k, prepend=audio_16k[0])
    hf_frames = hf_sig[: n_100 * 160].reshape(n_100, 160)
    hf_db = 20.0 * np.log10(np.sqrt(np.mean(hf_frames * hf_frames, axis=1) + 1e-12) + 1e-7)
    flux = np.maximum(0.0, np.diff(rms_db, prepend=rms_db[0])) + 0.7 * np.maximum(
        0.0, np.diff(hf_db, prepend=hf_db[0])
    )
    flux = flux.astype(np.float32)

    # Silero v5 native 16 kHz (512-sample = 32ms windows with 64-sample context)
    sess = _PixelModelHub.get_silero()
    if sess is not None:
        chunk_sz = 512
        ctx_sz = 64
        n_chunks = audio_16k.size // chunk_sz
        probs = np.zeros(n_chunks, dtype=np.float32)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr_arr = np.array(SAMPLE_RATE_16K, dtype=np.int64)
        ctx = np.zeros(ctx_sz, dtype=np.float32)
        buf = np.empty((1, ctx_sz + chunk_sz), dtype=np.float32)
        for i in range(n_chunks):
            seg = audio_16k[i * chunk_sz : (i + 1) * chunk_sz]
            buf[0, :ctx_sz] = ctx
            buf[0, ctx_sz:] = seg
            out, state = sess.run(None, {"input": buf, "state": state, "sr": sr_arr})
            probs[i] = float(np.asarray(out).reshape(-1)[0])
            ctx = seg[-ctx_sz:]
        # Interpolate 31.25 Hz chunk centers onto 100 Hz grid, compensating ~20ms causal RNN lag
        t_chunks = (np.arange(n_chunks, dtype=np.float64) + 0.35) * (chunk_sz / float(SAMPLE_RATE_16K))
        t_100 = np.arange(n_100, dtype=np.float64) / float(FRAME_HZ)
        vad_100 = np.interp(t_100, t_chunks, probs).astype(np.float32)
    else:
        # Energy fallback if Silero ONNX absent
        floor = float(np.percentile(rms_db, 20))
        vad_100 = np.clip((rms_db - (floor + 6.0)) / 18.0, 0.0, 1.0).astype(np.float32)

    # Extract speech intervals with hysteresis
    intervals: List[Tuple[float, float]] = []
    active = False
    s_idx = 0
    silence_run = 0
    for k, p in enumerate(vad_100):
        if not active:
            if p >= 0.42:
                active = True
                s_idx = max(0, k - 2)
                silence_run = 0
        else:
            if p < 0.26:
                silence_run += 1
                if silence_run >= 12:
                    e_idx = k - silence_run + 2
                    if e_idx - s_idx >= 10:
                        intervals.append((s_idx / 100.0, e_idx / 100.0))
                    active = False
                    silence_run = 0
            else:
                silence_run = 0
    if active and (n_100 - s_idx) >= 10:
        intervals.append((s_idx / 100.0, n_100 / 100.0))

    return vad_100, rms_db, flux, intervals


def _transcribe_full_episode_gpu(
    audio_16k: np.ndarray,
    allow_cold_open_pass: bool = True,
    cold_open_head_s: Optional[float] = None,
) -> List[TranscribedSegment]:
    if audio_16k.size < SAMPLE_RATE_16K:
        return []
    pipe, model, is_cuda = _PixelModelHub.get_whisper()
    if pipe is None:
        return []

    _halluc_re = re.compile(
        r"(?:ご視聴|ありがとう|おやすみ|次の動画|お会いしましょう|字幕|チャンネル登録|高評価|subtitles?\s+by|amara\.org|transcribed\s+by|sous-titres?\s+par)",
        re.IGNORECASE,
    )
    # Keep CTranslate2 workspace compact (~2 GB) so Whisper + PyTorch CUDA + Windows Desktop
    # stay well below 16 GB WDDM VRAM and never spill into slow PCIe Shared GPU Memory!
    batch_sz = 14 if is_cuda else 4
    try:
        segs_iter, _ = pipe.transcribe(
            audio_16k,
            language=None,
            task="transcribe",
            beam_size=1,
            without_timestamps=False,
            word_timestamps=True,
            multilingual=True,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=180, threshold=0.32),
            condition_on_previous_text=False,
            batch_size=batch_sz,
        )
        raw_segs = list(segs_iter)

        # Silero VAD can clip quiet/whispered cold-open dialogue over intro music;
        # when the opening has sparse voiced speech, re-transcribe it without VAD.
        total_audio_s = float(audio_16k.size) / float(SAMPLE_RATE_16K)
        run_head = False
        head_s = 0.0
        cutoff_s = 0.0
        if allow_cold_open_pass and model is not None:
            if cold_open_head_s is not None and cold_open_head_s >= 12.0:
                head_s = min(float(cold_open_head_s), total_audio_s)
                cutoff_s = max(8.0, head_s - 0.5)
                run_head = True
            elif total_audio_s >= 600.0:
                head_s = min(96.0, total_audio_s)
                cutoff_s = head_s - 1.5
                run_head = True

        if run_head and head_s >= 12.0:
            voiced_head_s = sum(
                max(
                    0.0,
                    min(float(getattr(s, "end", 0.0) or 0.0), head_s)
                    - max(0.0, float(getattr(s, "start", 0.0) or 0.0)),
                )
                for s in raw_segs
                if float(getattr(s, "start", 0.0) or 0.0) < head_s
            )
            if voiced_head_s < 0.38 * head_s:
                try:
                    head_audio = audio_16k[: int(round(head_s * SAMPLE_RATE_16K))]
                    head_iter, head_info = model.transcribe(
                        head_audio,
                        language=None,
                        task="transcribe",
                        beam_size=1,
                        without_timestamps=False,
                        word_timestamps=True,
                        multilingual=True,
                        vad_filter=False,
                        condition_on_previous_text=False,
                    )
                    head_lang = str(getattr(head_info, "language", "") or "")
                    head_segs = []
                    for hseg in head_iter:
                        hs = float(getattr(hseg, "start", 0.0) or 0.0)
                        if hs >= cutoff_s:
                            continue
                        htxt = (getattr(hseg, "text", "") or "").strip()
                        if not htxt or _halluc_re.search(htxt):
                            continue
                        h_nosp = float(getattr(hseg, "no_speech_prob", 0.0) or 0.0)
                        if h_nosp > 0.72:
                            continue
                        hwords = list(getattr(hseg, "words", None) or [])
                        if hwords:
                            mean_wp = sum(float(getattr(w, "probability", 1.0) or 0.0) for w in hwords) / len(hwords)
                            w0_p = float(getattr(hwords[0], "probability", 1.0) or 0.0)
                            if mean_wp < 0.48 or (w0_p < 0.25 and mean_wp < 0.75):
                                continue
                        if head_lang and not getattr(hseg, "language", None):
                            try:
                                setattr(hseg, "language", head_lang)
                            except Exception:
                                pass
                        head_segs.append(hseg)
                    tail_segs = [s for s in raw_segs if float(getattr(s, "start", 0.0) or 0.0) >= cutoff_s]
                    raw_segs = head_segs + tail_segs
                except Exception as head_exc:
                    logger.debug("Cold-open unclipped Whisper pass skipped: %s", head_exc)
    except Exception as exc:
        logger.warning("Whisper full-episode transcription failed: %s", exc)
        return []

    _ABBREV_SET = {"mr.", "mrs.", "ms.", "dr.", "st.", "prof.", "lt.", "capt.", "sgt.", "jr.", "sr."}
    out: List[TranscribedSegment] = []
    for seg in raw_segs:
        txt = (seg.text or "").strip()
        if not txt or _halluc_re.search(txt):
            continue
        clean = _clean_spoken_text(txt)
        if not clean:
            continue
        no_sp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_sp > 0.82:
            continue
        seg_lang = str(getattr(seg, "language", "") or "")
        words: List[TranscribedWord] = []
        for w in getattr(seg, "words", None) or []:
            wt = (w.word or "").strip()
            if wt:
                words.append(
                    TranscribedWord(
                        start=float(w.start),
                        end=float(w.end),
                        word=wt,
                        prob=float(getattr(w, "probability", 0.7) or 0.7),
                    )
                )
        if not words:
            s_t = float(seg.start)
            e_t = max(s_t + 0.25, float(seg.end))
            out.append(
                TranscribedSegment(
                    start=s_t,
                    end=e_t,
                    text=txt,
                    clean_text=clean,
                    lang=seg_lang,
                    words=[],
                    no_speech_prob=no_sp,
                )
            )
            continue

        # Split multi-sentence batched Whisper segments into natural utterance units at acoustic pauses (>=0.40s)
        # or sentence-ending punctuation (.?!) so cues never span across silences or lump multiple sentences!
        chunks: List[List[TranscribedWord]] = []
        cur_w: List[TranscribedWord] = [words[0]]
        for w_cur in words[1:]:
            prev_w = cur_w[-1]
            gap = w_cur.start - prev_w.end
            pw_low = prev_w.word.lower().strip("\"'”) ")
            ends_sent = (
                bool(prev_w.word)
                and prev_w.word.rstrip("\"'”) ").endswith((".", "?", "!"))
                and pw_low not in _ABBREV_SET
            )
            cur_dur = prev_w.end - cur_w[0].start
            if gap >= 0.40 or (ends_sent and (gap >= 0.12 or cur_dur >= 1.65 or len(cur_w) >= 5)):
                chunks.append(cur_w)
                cur_w = [w_cur]
            else:
                cur_w.append(w_cur)
        if cur_w:
            chunks.append(cur_w)

        for ch in chunks:
            ch_txt = " ".join(w.word for w in ch).strip()
            ch_clean = _clean_spoken_text(ch_txt)
            if not ch_clean:
                continue
            s_t = ch[0].start
            e_t = max(s_t + 0.25, ch[-1].end)
            out.append(
                TranscribedSegment(
                    start=s_t,
                    end=e_t,
                    text=ch_txt,
                    clean_text=ch_clean,
                    lang=seg_lang,
                    words=ch,
                    no_speech_prob=no_sp,
                )
            )
    return out


# ---------------------------------------------------------------------------
# CTC Viterbi Character Forced Aligner (Wav2Vec2 16 kHz -> ±15 ms Onset/End)
# ---------------------------------------------------------------------------

def _text_to_w2v_tokens(text: str, vocab: Dict[str, int]) -> List[int]:
    norm = unicodedata.normalize("NFKD", text or "")
    ascii_up = "".join(c for c in norm if not unicodedata.combining(c)).upper()
    ascii_up = re.sub(r"[^A-Z' ]+", " ", ascii_up)
    ascii_up = re.sub(r"\s+", " ", ascii_up).strip()
    if not ascii_up:
        return []
    sep_id = vocab.get("|", 4)
    tokens: List[int] = []
    for ch in ascii_up:
        if ch == " ":
            tokens.append(sep_id)
        elif ch in vocab:
            tokens.append(vocab[ch])
    return tokens


def _ctc_viterbi_from_log_probs(
    log_probs: np.ndarray,
    tokens: List[int],
    vocab: Dict[str, int],
    i0_sample: int,
    rms_db_100hz: Optional[np.ndarray] = None,
    flux_100hz: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Run exact CTC Viterbi forced alignment on `(T, V)` log-probabilities."""
    T, _ = log_probs.shape
    L = len(tokens)
    if T < L + 2:
        return None

    probs = np.exp(log_probs)
    sep_id = vocab.get("|", 4)

    # Standard CTC expanded state sequence: [blank, tok_0, blank, tok_1, ..., tok_{L-1}, blank]
    blank = 0
    S = 2 * L + 1
    ext_tokens = np.empty(S, dtype=np.int32)
    ext_tokens[0::2] = blank
    ext_tokens[1::2] = tokens

    neg_inf = np.float32(-1e15)
    lp32 = np.asarray(log_probs, dtype=np.float32)
    dp = np.full((T, S), neg_inf, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = lp32[0, blank]
    if S > 1:
        dp[0, 1] = lp32[0, ext_tokens[1]]

    skip_ok = np.zeros(S, dtype=bool)
    for s in range(2, S):
        if ext_tokens[s] != blank and ext_tokens[s] != ext_tokens[s - 2]:
            skip_ok[s] = True

    s_idx = np.arange(S, dtype=np.int32)
    s_minus1 = s_idx[:-1]
    s_minus2 = s_idx[:-2]
    skip_tail = skip_ok[2:]
    best_prev = np.empty(S, dtype=np.float32)
    best_src = np.empty(S, dtype=np.int32)
    lp_ext = lp32[:, ext_tokens]

    for t in range(1, T):
        prev_row = dp[t - 1]
        best_prev[:] = prev_row
        best_src[:] = s_idx
        cand1 = prev_row[:-1]
        better1 = cand1 > best_prev[1:]
        best_prev[1:] = np.where(better1, cand1, best_prev[1:])
        best_src[1:] = np.where(better1, s_minus1, best_src[1:])
        if S > 2:
            cand2 = prev_row[:-2]
            better2 = skip_tail & (cand2 > best_prev[2:])
            best_prev[2:] = np.where(better2, cand2, best_prev[2:])
            best_src[2:] = np.where(better2, s_minus2, best_src[2:])

        dp[t] = best_prev + lp_ext[t]
        bp[t] = best_src

    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.empty(T, dtype=np.int32)
    cur = int(end_s)
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    char_frames: List[Tuple[int, int, float]] = []
    for t in range(T):
        st = int(path[t])
        if st % 2 == 1:
            tok_idx = (st - 1) // 2
            tid = tokens[tok_idx]
            if tid != sep_id:
                p_char = float(probs[t, tid])
                p_nonblank = float(1.0 - probs[t, blank])
                conf = 0.65 * p_char + 0.35 * p_nonblank
                char_frames.append((t, tok_idx, conf))

    if not char_frames:
        return None

    # Guard against detached stray character latching onto previous/next speaker across >260ms silence:
    while len(char_frames) >= 2:
        t0_f, ti0, _ = char_frames[0]
        t1_f, ti1, _ = char_frames[1]
        if ti1 <= ti0 + 1 and (t1_f - t0_f) > 13:
            char_frames.pop(0)
        else:
            break
    while len(char_frames) >= 2:
        tn_f, tin, _ = char_frames[-1]
        tp_f, tip, _ = char_frames[-2]
        if tin <= tip + 1 and (tn_f - tp_f) > 13:
            char_frames.pop()
        else:
            break

    first_t = char_frames[0][0]
    last_t = char_frames[-1][0]

    first_confs = [c for _, ti, c in char_frames if ti < min(5, L)]
    last_confs = [c for _, ti, c in char_frames if ti >= max(0, L - 5)]
    first_w_conf = float(np.mean(first_confs)) if first_confs else 0.0
    last_w_conf = float(np.mean(last_confs)) if last_confs else 0.0

    onset_s = (i0_sample / float(SAMPLE_RATE_16K)) + first_t * 0.020
    offset_s = (i0_sample / float(SAMPLE_RATE_16K)) + (last_t + 1) * 0.020

    if flux_100hz is not None and rms_db_100hz is not None and first_w_conf >= 0.35:
        k_100 = int(round(onset_s * FRAME_HZ))
        lo_k = max(2, k_100 - 5)
        hi_k = min(flux_100hz.size - 2, k_100 + 3)
        if hi_k > lo_k:
            local_slice = flux_100hz[lo_k : hi_k + 1]
            pk = lo_k + int(np.argmax(local_slice))
            if float(flux_100hz[pk]) >= 3.5 and abs((pk / 100.0) - onset_s) <= 0.045:
                onset_s = pk / 100.0

    return onset_s, offset_s, first_w_conf, last_w_conf


def ctc_force_align_utterance(
    audio_16k: np.ndarray,
    win_start_s: float,
    win_end_s: float,
    transcript_text: str,
    rms_db_100hz: Optional[np.ndarray] = None,
    flux_100hz: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, float, float]]:
    """Force-align a single `transcript_text` onto `audio_16k[win_start_s:win_end_s]`."""
    res_list = ctc_force_align_batch(
        audio_16k=audio_16k,
        requests=[(win_start_s, win_end_s, transcript_text)],
        rms_db_100hz=rms_db_100hz,
        flux_100hz=flux_100hz,
    )
    return res_list[0] if res_list else None


def ctc_force_align_batch(
    audio_16k: np.ndarray,
    requests: Sequence[Tuple[float, float, str]],
    rms_db_100hz: Optional[np.ndarray] = None,
    flux_100hz: Optional[np.ndarray] = None,
) -> List[Optional[Tuple[float, float, float, float]]]:
    """Batched Wav2Vec2 CTC forced alignment (~45x faster on CUDA GPUs, exact CPU fallback)."""
    n_req = len(requests)
    if n_req == 0:
        return []
    sess, vocab = _PixelModelHub.get_wav2vec2()
    gpu_w2v = _PixelModelHub._w2v_gpu
    if vocab is None or (gpu_w2v is None and sess is None):
        return [None] * n_req

    sep_id = vocab.get("|", 4)
    min_samples = int(0.28 * SAMPLE_RATE_16K)
    max_samples = int(12.0 * SAMPLE_RATE_16K)

    valid_idx: List[int] = []
    valid_wavs: List[np.ndarray] = []
    valid_tokens: List[List[int]] = []
    valid_i0: List[int] = []

    for req_i, (win_start_s, win_end_s, transcript_text) in enumerate(requests):
        i0 = max(0, int(round(win_start_s * SAMPLE_RATE_16K)))
        i1 = min(audio_16k.size, int(round(win_end_s * SAMPLE_RATE_16K)))
        if i1 - i0 < min_samples or i1 - i0 > max_samples:
            continue
        toks = _text_to_w2v_tokens(transcript_text, vocab)
        if sum(1 for t in toks if t != sep_id) < 2:
            continue
        wav = audio_16k[i0:i1].astype(np.float32)
        std = float(np.std(wav))
        if std < 1e-5:
            continue
        wav_norm = (wav - float(np.mean(wav))) / std
        valid_idx.append(req_i)
        valid_wavs.append(wav_norm)
        valid_tokens.append(toks)
        valid_i0.append(i0)

    out_all: List[Optional[Tuple[float, float, float, float]]] = [None] * n_req
    if not valid_idx:
        return out_all

    if gpu_w2v is not None:
        log_probs_list = gpu_w2v.forward_batch_waveforms(valid_wavs, batch_size=12, max_batch_samples=480_000)

        def _solve_vit(k: int) -> Optional[Tuple[float, float, float, float]]:
            return _ctc_viterbi_from_log_probs(
                log_probs=log_probs_list[k],
                tokens=valid_tokens[k],
                vocab=vocab,
                i0_sample=valid_i0[k],
                rms_db_100hz=rms_db_100hz,
                flux_100hz=flux_100hz,
            )

        if len(valid_idx) >= 16:
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
                vit_res = list(ex.map(_solve_vit, range(len(valid_idx))))
        else:
            vit_res = [_solve_vit(k) for k in range(len(valid_idx))]

        for k, orig_i in enumerate(valid_idx):
            out_all[orig_i] = vit_res[k]
        return out_all

    # CPU ONNX fallback
    inp_name = sess.get_inputs()[0].name

    def _cpu_one(k: int) -> Optional[Tuple[float, float, float, float]]:
        logits = sess.run(None, {inp_name: valid_wavs[k][None, :]})[0][0]
        l_max = np.max(logits, axis=1, keepdims=True)
        lp = logits - l_max - np.log(np.sum(np.exp(logits - l_max), axis=1, keepdims=True) + 1e-12)
        return _ctc_viterbi_from_log_probs(
            log_probs=lp,
            tokens=valid_tokens[k],
            vocab=vocab,
            i0_sample=valid_i0[k],
            rms_db_100hz=rms_db_100hz,
            flux_100hz=flux_100hz,
        )

    if len(valid_idx) >= 4:
        with ThreadPoolExecutor(max_workers=min(8, max(2, (os.cpu_count() or 8) // 3))) as ex:
            cpu_res = list(ex.map(_cpu_one, range(len(valid_idx))))
    else:
        cpu_res = [_cpu_one(k) for k in range(len(valid_idx))]

    for k, orig_i in enumerate(valid_idx):
        out_all[orig_i] = cpu_res[k]
    return out_all


# ---------------------------------------------------------------------------
# Reference Bundle Cache, Async Media Prefetcher & Embedded Track Audit
# ---------------------------------------------------------------------------

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: Dict[Tuple[Any, ...], ReferenceBundle] = {}
_MAX_BUNDLE_CACHE = 3

_PREFETCH_LOCK = threading.Lock()
_PREFETCH_FUTURES: Dict[Tuple[Any, ...], Future] = {}
_PREFETCH_EXECUTOR: Optional[ThreadPoolExecutor] = None
_MAX_PREFETCH_CACHE = 4


def _make_media_key(
    ref_path: Any,
    ref_lang: Optional[str],
    ref_stream: Optional[int],
) -> Tuple[Any, ...]:
    ref_path = os.fspath(ref_path)
    real_p = os.path.realpath(ref_path)
    try:
        st = os.stat(real_p)
        return (real_p, st.st_mtime_ns, st.st_size, (ref_lang or "").lower(), ref_stream)
    except OSError:
        return (real_p, 0, 0, (ref_lang or "").lower(), ref_stream)


def _extract_raw_media_io(
    ref_path: Any,
    ref_lang: Optional[str] = None,
    ref_stream: Optional[int] = None,
    fps: Optional[float] = None,
) -> Dict[str, Any]:
    """Perform pure container demux + FFmpeg NVDEC/PCM + embedded sub I/O (safe to prefetch!)."""
    ref_path = os.fspath(ref_path)
    probe = _probe_container_full(ref_path)
    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    duration_s = float(fmt.get("duration") or 0.0)

    has_video = any(s.get("codec_type") == "video" for s in streams)
    vid_h = 0
    for s in streams:
        if s.get("codec_type") == "video":
            vid_h = max(vid_h, int(s.get("height") or 0))
    det_fps = float(fps or 0.0)
    if det_fps <= 0.0:
        for s in streams:
            if s.get("codec_type") == "video":
                r_fr = str(s.get("r_frame_rate") or s.get("avg_frame_rate") or "")
                if "/" in r_fr:
                    num, den = r_fr.split("/", 1)
                    try:
                        if float(den) > 0:
                            det_fps = float(num) / float(den)
                            break
                    except ValueError:
                        pass
    if det_fps <= 0.0:
        det_fps = 23.976

    chapters_s: List[float] = []
    for ch in probe.get("chapters") or []:
        try:
            st_t = float(ch.get("start_time") or 0.0)
            if st_t > 1.0:
                chapters_s.append(st_t)
        except (TypeError, ValueError):
            pass

    audio_st = _select_best_audio_stream(streams, ref_lang, ref_stream)
    audio_idx = int(audio_st["index"]) if audio_st and "index" in audio_st else None
    audio_ch = int((audio_st or {}).get("channels") or 2)
    audio_lang = str(((audio_st or {}).get("tags") or {}).get("language") or ref_lang or "eng").lower()

    sub_st = _select_best_embedded_sub_stream(streams, audio_lang)
    sub_idx: Optional[int] = None
    emb_lang = ""
    if sub_st is not None:
        sub_idx = int(sub_st["index"])
        emb_lang = str((sub_st.get("tags") or {}).get("language") or audio_lang or "en").lower()

    audio_16k, black_cuts, shot_cuts, raw_emb_subs = _extract_audio_and_video_cuts_single_pass(
        ref_path,
        audio_stream_idx=audio_idx,
        channels=audio_ch,
        has_video=has_video,
        fps=det_fps,
        video_height=vid_h or 1080,
        duration_s=duration_s,
        sub_stream_idx=sub_idx,
    )
    if duration_s <= 0.0 and audio_16k.size > 0:
        duration_s = audio_16k.size / float(SAMPLE_RATE_16K)

    if sub_idx is not None and raw_emb_subs is None:
        try:
            raw_emb_subs = vad.extract_embedded_subtitles(ref_path, stream_index=sub_idx)
        except Exception as exc:
            logger.debug("Embedded subtitle extraction skipped: %s", exc)
            raw_emb_subs = None

    # Compute Silero VAD + acoustic flux inside the background prefetch thread so GPU thread waits 0ms!
    vad_100, rms_db_100, flux_100, ref_intervals = _compute_16k_vad_and_acoustic_features(audio_16k)
    if not black_cuts and rms_db_100.size >= 100:
        deep_quiet = (rms_db_100 < -45.5) & (vad_100 < 0.06)
        in_q = False
        q_start = 0
        for idx_q, q_val in enumerate(deep_quiet):
            if q_val and not in_q:
                in_q = True
                q_start = idx_q
            elif not q_val and in_q:
                in_q = False
                if (idx_q - q_start) >= 30:
                    black_cuts.append(0.5 * (q_start + idx_q) / float(FRAME_HZ))

    return {
        "duration_s": duration_s,
        "det_fps": det_fps,
        "chapters_s": chapters_s,
        "audio_lang": audio_lang,
        "audio_16k": audio_16k,
        "vad_100": vad_100,
        "rms_db_100": rms_db_100,
        "flux_100": flux_100,
        "ref_intervals": ref_intervals,
        "black_cuts": black_cuts,
        "shot_cuts": shot_cuts,
        "raw_emb_subs": raw_emb_subs,
        "emb_lang": emb_lang,
    }


def prefetch_episode_media_async(
    ref_path: Any,
    ref_lang: Optional[str] = None,
    ref_stream: Optional[int] = None,
    fps: Optional[float] = None,
) -> Optional[Future]:
    """Asynchronously demux & decode `ref_path` in the background while GPU aligns the previous episode."""
    global _PREFETCH_EXECUTOR
    ref_path = os.fspath(ref_path)
    if not os.path.exists(ref_path) or vad.is_subtitle_file_path(ref_path) or str(ref_path).lower().endswith(".pcm"):
        return None
    cache_key = _make_media_key(ref_path, ref_lang, ref_stream)
    with _BUNDLE_LOCK:
        if cache_key in _BUNDLE_CACHE:
            return None
    with _PREFETCH_LOCK:
        if cache_key in _PREFETCH_FUTURES:
            return _PREFETCH_FUTURES[cache_key]
        while len(_PREFETCH_FUTURES) >= _MAX_PREFETCH_CACHE:
            oldest_k = next(iter(_PREFETCH_FUTURES))
            _PREFETCH_FUTURES.pop(oldest_k, None)
        if _PREFETCH_EXECUTOR is None:
            _PREFETCH_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="subsync_io_prefetch")
        fut = _PREFETCH_EXECUTOR.submit(_extract_raw_media_io, ref_path, ref_lang, ref_stream, fps)
        _PREFETCH_FUTURES[cache_key] = fut
        return fut


def _fast_ctc_audit_embedded_cues(
    emb_cues: List[EmbeddedCue],
    audio_16k: np.ndarray,
    rms_db_100: np.ndarray,
    flux_100: np.ndarray,
    shot_cuts: np.ndarray,
    fps: float = 23.976,
) -> bool:
    """Fast GPU Wav2Vec2-CTC direct audio verification & ±15ms phoneme recalibration (~1.8s vs 25s Whisper).

    Returns True ONLY if >= 45% of spoken cues lock onto real 16 kHz speech phonemes within ±0.80s
    with high character confidence (`fw_conf >= 0.45`). Otherwise returns False so the caller
    transparently falls back to full-episode Whisper audit (handling shifted CC or synthetic audio).
    """
    ec_targets: List[int] = []
    ec_reqs: List[Tuple[float, float, str]] = []
    for idx_ec, ec in enumerate(emb_cues):
        if ec.is_sdh or ec.is_sign:
            ec.refined_start = ec.start
            ec.refined_end = ec.end
            continue
        prev_e = emb_cues[idx_ec - 1].end if idx_ec > 0 else 0.0
        next_s = emb_cues[idx_ec + 1].start if idx_ec + 1 < len(emb_cues) else (ec.end + 2.0)
        w_lo = max(0.0, max(prev_e - 0.06, ec.start - 0.80))
        w_hi = min(max(ec.end + 0.35, next_s + 0.10), ec.end + 0.90)
        if w_hi <= w_lo + 0.28:
            w_lo = max(0.0, ec.start - 0.45)
            w_hi = ec.end + 0.45
        ec_targets.append(idx_ec)
        ec_reqs.append((w_lo, w_hi, ec.clean_text))

    spoken_total = len(ec_targets)
    if spoken_total < 20:
        return False

    ctc_results = ctc_force_align_batch(
        audio_16k=audio_16k,
        requests=ec_reqs,
        rms_db_100hz=rms_db_100,
        flux_100hz=flux_100,
    )

    locked = sum(
        1
        for idx_ec, ctc in zip(ec_targets, ctc_results)
        if ctc is not None and ctc[2] >= 0.45 and abs(ctc[0] - emb_cues[idx_ec].start) <= 0.80
    )
    if locked < max(18, int(0.45 * spoken_total)):
        for ec in emb_cues:
            ec.refined_start = None
            ec.refined_end = None
            ec.ctc_conf = 0.0
        return False

    eff_fps = fps if fps > 10.0 else 23.976
    for idx_ec, ctc in zip(ec_targets, ctc_results):
        ec = emb_cues[idx_ec]
        if ctc is not None:
            on_s, off_s, fw_conf, lw_conf = ctc
            if fw_conf >= 0.42 and abs(on_s - ec.start) <= 0.80:
                new_s = max(0.0, on_s - EDITORIAL_PREROLL_S)
                new_s = _snap_to_shot_cut(new_s, shot_cuts, eff_fps)
                orig_dur = ec.end - ec.start
                min_dur = max(0.80, min(2.4, len(ec.clean_text) / 20.0))
                if lw_conf >= 0.42 and off_s > on_s + 0.15:
                    new_e = max(new_s + min_dur, off_s + 0.14)
                else:
                    new_e = new_s + orig_dur
                ec.refined_start = new_s
                ec.refined_end = new_e
                ec.ctc_conf = fw_conf
                continue
        ec.refined_start = ec.start
        ec.refined_end = max(ec.start + 0.4, ec.end)
        ec.ctc_conf = 0.0

    for k in range(len(emb_cues) - 1):
        c_cur = emb_cues[k]
        c_nxt = emb_cues[k + 1]
        if c_cur.refined_end is not None and c_nxt.refined_start is not None:
            if c_cur.refined_end > c_nxt.refined_start - 0.070:
                c_cur.refined_end = max(
                    (c_cur.refined_start or c_cur.start) + 0.35,
                    c_nxt.refined_start - 0.070,
                )
    return True


def _transcribe_uncovered_speech_gpu(
    audio_16k: np.ndarray,
    ref_intervals: Sequence[Tuple[float, float]],
    emb_cues: Sequence[EmbeddedCue],
) -> List[TranscribedSegment]:
    """Transcribe ONLY active speech intervals not covered by embedded subtitles (e.g. Spanish Cartel scenes)."""
    if audio_16k.size < SAMPLE_RATE_16K or not ref_intervals:
        return []
    dur_s = audio_16k.size / float(SAMPLE_RATE_16K)
    n_grid = int(math.ceil(dur_s * FRAME_HZ)) + 2
    covered = np.zeros(n_grid, dtype=bool)
    for ec in emb_cues:
        if ec.is_sdh or ec.is_sign:
            continue
        s_c = (ec.refined_start if ec.refined_start is not None else ec.start) - 0.55
        e_c = (ec.refined_end if ec.refined_end is not None else ec.end) + 0.55
        i0 = max(0, int(math.floor(s_c * FRAME_HZ)))
        i1 = min(n_grid, int(math.ceil(e_c * FRAME_HZ)))
        if i1 > i0:
            covered[i0:i1] = True

    uncov_raw: List[Tuple[float, float]] = []
    for iv_s, iv_e in ref_intervals:
        if (iv_e - iv_s) < 1.10:
            continue
        i0 = max(0, int(round(iv_s * FRAME_HZ)))
        i1 = min(n_grid, int(round(iv_e * FRAME_HZ)))
        if i1 > i0 and float(np.mean(covered[i0:i1])) < 0.35:
            uncov_raw.append((max(0.0, iv_s - 0.35), min(dur_s, iv_e + 0.35)))

    if not uncov_raw:
        return []

    slices: List[Tuple[float, float]] = [uncov_raw[0]]
    for s_u, e_u in uncov_raw[1:]:
        ps, pe = slices[-1]
        if s_u <= pe + 2.20:
            slices[-1] = (ps, max(pe, e_u))
        else:
            slices.append((s_u, e_u))

    total_uncov_s = sum(e_u - s_u for s_u, e_u in slices)
    if total_uncov_s < 1.10:
        return []

    pad_zeros = np.zeros(int(0.40 * SAMPLE_RATE_16K), dtype=np.float32)
    pieces: List[np.ndarray] = []
    mapping: List[Tuple[float, float, float]] = []  # (cat_start_s, cat_end_s, orig_start_s)
    cur_samples = 0
    for s_u, e_u in slices:
        a0 = max(0, int(round(s_u * SAMPLE_RATE_16K)))
        a1 = min(audio_16k.size, int(round(e_u * SAMPLE_RATE_16K)))
        if a1 <= a0:
            continue
        chunk = audio_16k[a0:a1]
        cat_s = cur_samples / float(SAMPLE_RATE_16K)
        cur_samples += chunk.size
        cat_e = cur_samples / float(SAMPLE_RATE_16K)
        mapping.append((cat_s, cat_e, a0 / float(SAMPLE_RATE_16K)))
        pieces.append(chunk)
        pieces.append(pad_zeros)
        cur_samples += pad_zeros.size

    if not pieces:
        return []

    concat_audio = np.concatenate(pieces)
    cat_segs = _transcribe_full_episode_gpu(concat_audio, allow_cold_open_pass=False)
    if not cat_segs:
        return []

    cat_starts = np.asarray([m[0] for m in mapping], dtype=np.float64)

    def _map_t(t_cat: float) -> float:
        idx_m = max(0, min(len(mapping) - 1, int(np.searchsorted(cat_starts, t_cat, side="right")) - 1))
        c_lo, c_hi, o_lo = mapping[idx_m]
        clamped = min(max(t_cat, c_lo), c_hi)
        return o_lo + (clamped - c_lo)

    remapped: List[TranscribedSegment] = []
    for seg in cat_segs:
        ns = _map_t(seg.start)
        ne = max(ns + 0.25, _map_t(seg.end))
        nwords = [
            TranscribedWord(start=_map_t(w.start), end=max(_map_t(w.start) + 0.05, _map_t(w.end)), word=w.word, prob=w.prob)
            for w in seg.words
        ]
        remapped.append(
            TranscribedSegment(
                start=ns,
                end=ne,
                text=seg.text,
                clean_text=seg.clean_text,
                lang=seg.lang,
                words=nwords,
                no_speech_prob=seg.no_speech_prob,
            )
        )
    return remapped
def extract_pixel_reference_bundle(
    ref_path: Any,
    ref_lang: Optional[str] = None,
    ref_stream: Optional[int] = None,
    fps: Optional[float] = None,
) -> ReferenceBundle:
    ref_path = os.fspath(ref_path)
    cache_key = _make_media_key(ref_path, ref_lang, ref_stream)

    with _BUNDLE_LOCK:
        cached = _BUNDLE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    # Consume background prefetched media I/O + Silero VAD if available!
    pref_fut: Optional[Future] = None
    with _PREFETCH_LOCK:
        pref_fut = _PREFETCH_FUTURES.pop(cache_key, None)

    if pref_fut is not None:
        media = pref_fut.result()
    else:
        media = _extract_raw_media_io(ref_path, ref_lang=ref_lang, ref_stream=ref_stream, fps=fps)

    duration_s = media["duration_s"]
    det_fps = float(fps) if (fps and fps > 0.0) else media["det_fps"]
    chapters_s = media["chapters_s"]
    audio_lang = media["audio_lang"]
    audio_16k = media["audio_16k"]
    vad_100 = media["vad_100"]
    rms_db_100 = media["rms_db_100"]
    flux_100 = media["flux_100"]
    ref_intervals = media["ref_intervals"]
    black_cuts = media["black_cuts"]
    shot_cuts = media["shot_cuts"]
    raw_emb_subs = media["raw_emb_subs"]

    # 1. Parse embedded subtitle stream first (if present) so valid studio tracks can use the
    #    1.8s Wav2Vec2-CTC fast-audit + uncovered-speech-only Whisper path (~24s saved per episode!)
    emb_cues: List[EmbeddedCue] = []
    emb_lang = media["emb_lang"]
    emb_emb = None
    emb_valid = False

    if raw_emb_subs is not None:
        for ev in getattr(raw_emb_subs, "events", []):
            if getattr(ev, "is_comment", False):
                continue
            s_t = ev.start / 1000.0
            e_t = ev.end / 1000.0
            if e_t <= s_t:
                continue
            raw_t = getattr(ev, "text", "") or getattr(ev, "plaintext", "") or ""
            is_sdh = vad.is_pure_sdh_non_speech(raw_t)
            is_sign = (not is_sdh) and _is_visual_sign(raw_t)
            clean_t = _clean_spoken_text(raw_t)
            if not clean_t and not is_sign:
                continue
            emb_cues.append(
                EmbeddedCue(
                    start=s_t,
                    end=e_t,
                    text=raw_t,
                    clean_text=clean_t or _strip_tags(raw_t),
                    is_sign=is_sign,
                    is_sdh=is_sdh,
                )
            )

    can_try_fast_ctc = (
        len(emb_cues) >= 25
        and emb_lang[:2] in ("", "en")
        and audio_lang[:2] in ("", "en", "un")
    )
    if can_try_fast_ctc and _fast_ctc_audit_embedded_cues(
        emb_cues, audio_16k, rms_db_100, flux_100, shot_cuts, fps=det_fps
    ):
        emb_emb = encode_multilingual_texts([c.clean_text for c in emb_cues])
        if emb_emb is not None:
            emb_valid = True
            is_synthetic = False
            whisper_segs = _transcribe_uncovered_speech_gpu(audio_16k, ref_intervals, emb_cues)
            whisper_emb = encode_multilingual_texts([s.clean_text for s in whisper_segs]) if whisper_segs else None
        else:
            whisper_segs = []
            whisper_emb = None
            is_synthetic = False

    if not emb_valid:
        whisper_segs = _transcribe_full_episode_gpu(audio_16k)
        total_words = sum(len(s.words) for s in whisper_segs)
        is_synthetic = (total_words < 15) and (len(ref_intervals) >= 8)
        if is_synthetic:
            emb_cues = []
        whisper_emb = None
        if whisper_segs and not is_synthetic:
            whisper_emb = encode_multilingual_texts([s.clean_text for s in whisper_segs])

        if len(emb_cues) >= 20 and whisper_segs and whisper_emb is not None:
            emb_emb = encode_multilingual_texts([c.clean_text for c in emb_cues])
            if emb_emb is not None:
                emb_valid = _audit_and_recalibrate_embedded_cues(
                    emb_cues, emb_emb, whisper_segs, whisper_emb, audio_16k, rms_db_100, flux_100, shot_cuts
                )

    # When no valid embedded subtitle track exists (e.g. Elementary S01), refine English Whisper
    # utterance boundaries directly via GPU-batched 16 kHz Wav2Vec2 CTC forced alignment!
    if not emb_valid and whisper_segs and not is_synthetic:
        ws_targets: List[int] = []
        ws_reqs: List[Tuple[float, float, str]] = []
        for idx_ws, ws in enumerate(whisper_segs):
            if ws.lang in ("", "en", "eng") and len(ws.clean_text) >= 4:
                v0_w = max(0, int(round(ws.start * FRAME_HZ)))
                v1_w = min(vad_100.size, int(round(max(ws.start + 0.25, ws.end) * FRAME_HZ)))
                vad_w_mean = float(np.mean(vad_100[v0_w:v1_w])) if v1_w > v0_w else 1.0
                if vad_w_mean < 0.28 and ws.words and ws.words[0].prob >= 0.50:
                    continue
                prev_e = whisper_segs[idx_ws - 1].end if idx_ws > 0 else 0.0
                next_s = whisper_segs[idx_ws + 1].start if idx_ws + 1 < len(whisper_segs) else ws.end + 2.0
                w_lo = max(0.0, max(prev_e - 0.04, ws.start - 0.50))
                w_hi = min(next_s + 0.06, ws.end + 0.50)
                if w_hi <= w_lo + 0.25:
                    w_lo = max(0.0, ws.start - 0.35)
                    w_hi = ws.end + 0.35
                ws_targets.append(idx_ws)
                ws_reqs.append((w_lo, w_hi, ws.clean_text))

        if ws_reqs:
            ctc_outs = ctc_force_align_batch(
                audio_16k=audio_16k,
                requests=ws_reqs,
                rms_db_100hz=rms_db_100,
                flux_100hz=flux_100,
            )
            for idx_ws, ctc in zip(ws_targets, ctc_outs):
                if ctc is not None:
                    ws = whisper_segs[idx_ws]
                    on_s, off_s, fw_conf, lw_conf = ctc
                    if fw_conf >= 0.45 and abs(on_s - ws.start) <= 0.55:
                        ws.start = on_s
                    if lw_conf >= 0.45 and off_s > ws.start + 0.15 and abs(off_s - ws.end) <= 0.65:
                        ws.end = off_s

    bundle = ReferenceBundle(
        ref_path=ref_path,
        duration_s=duration_s,
        fps=det_fps,
        audio_lang=audio_lang,
        audio_16k=audio_16k,
        vad_100hz=vad_100,
        rms_db_100hz=rms_db_100,
        flux_100hz=flux_100,
        ref_intervals=ref_intervals,
        chapters_s=sorted(chapters_s),
        black_cuts_s=sorted(black_cuts),
        shot_cuts_s=shot_cuts,
        whisper_segments=whisper_segs,
        whisper_emb=whisper_emb,
        embedded_cues=emb_cues,
        embedded_lang=emb_lang,
        embedded_emb=emb_emb,
        embedded_valid=emb_valid,
        is_synthetic_audio=is_synthetic,
    )

    with _BUNDLE_LOCK:
        if len(_BUNDLE_CACHE) >= _MAX_BUNDLE_CACHE:
            oldest = next(iter(_BUNDLE_CACHE))
            _BUNDLE_CACHE.pop(oldest, None)
        _BUNDLE_CACHE[cache_key] = bundle
    return bundle


def _snap_to_shot_cut(t_start: float, shot_cuts: np.ndarray, fps: float) -> float:
    """Netflix/BBC timing rule: avoid starting a subtitle 1-3 frames before or 1-4 frames after a hard cut."""
    if shot_cuts.size == 0:
        return t_start
    idx = int(np.searchsorted(shot_cuts, t_start))
    frame_s = 1.0 / (fps if fps > 10.0 else 23.976)
    for cand_idx in (idx - 1, idx):
        if 0 <= cand_idx < shot_cuts.size:
            cut_t = float(shot_cuts[cand_idx])
            delta = t_start - cut_t
            # If subtitle starts within [-3 frames, +4 frames] of a shot cut, snap cleanly to cut + 2 frames (or cut)
            if -3.2 * frame_s <= delta <= 4.2 * frame_s:
                return cut_t + 0.002
    return t_start


def _audit_and_recalibrate_embedded_cues(
    emb_cues: List[EmbeddedCue],
    emb_emb: np.ndarray,
    whisper_segs: List[TranscribedSegment],
    whisper_emb: np.ndarray,
    audio_16k: np.ndarray,
    rms_db_100: np.ndarray,
    flux_100: np.ndarray,
    shot_cuts: np.ndarray,
) -> bool:
    """Audit embedded MKV track against GPU Whisper and recalibrate sloppy CC timestamps via batched CTC."""
    w_starts = np.asarray([w.start for w in whisper_segs], dtype=np.float64)
    matched_pts: List[Tuple[int, float]] = []
    direct_w: Dict[int, Tuple[TranscribedSegment, float]] = {}

    for i, ec in enumerate(emb_cues):
        if ec.is_sdh or ec.is_sign:
            continue
        # Find Whisper segments within ±4.0s
        lo = int(np.searchsorted(w_starts, ec.start - 4.0))
        hi = int(np.searchsorted(w_starts, ec.end + 4.0))
        best_sim = -1.0
        best_w: Optional[TranscribedSegment] = None
        for j in range(max(0, lo - 1), min(len(whisper_segs), hi + 1)):
            sim = float(emb_emb[i] @ whisper_emb[j]) + _cognate_bonus(
                ec.clean_text, whisper_segs[j].clean_text
            )
            if sim > best_sim:
                best_sim = sim
                best_w = whisper_segs[j]
        if best_w is not None and best_sim >= 0.58:
            ec_dur = ec.end - ec.start
            w_dur = best_w.end - best_w.start
            if abs(w_dur - ec_dur) <= 1.65:
                matched_pts.append((i, best_w.start - ec.start))
            direct_w[i] = (best_w, best_sim)

    spoken_total = max(1, sum(1 for c in emb_cues if not c.is_sdh and not c.is_sign))
    if len(matched_pts) < max(12, int(0.24 * spoken_total)):
        logger.warning(
            "Embedded subtitle track failed audio integrity audit (%d/%d matched); ignoring it.",
            len(matched_pts),
            spoken_total,
        )
        return False

    matched_offsets = [off for _, off in matched_pts]
    global_med_shift = float(np.median(matched_offsets))
    if abs(global_med_shift) > 8.0:
        logger.warning(
            "Embedded subtitle track is desynchronized by %.2fs vs audio; ignoring its timing.",
            global_med_shift,
        )
        return False

    # Compute local rolling Whisper-vs-CC shift per embedded cue (captures ±1.2s AMZN Roll-Up CC drift per scene!)
    pt_indices = np.asarray([idx_m for idx_m, _ in matched_pts], dtype=np.int32)
    pt_offs = np.asarray(matched_offsets, dtype=np.float64)
    local_shifts = np.full(len(emb_cues), global_med_shift, dtype=np.float64)
    for idx_ec in range(len(emb_cues)):
        pos = int(np.searchsorted(pt_indices, idx_ec))
        lo_p = max(0, pos - 5)
        hi_p = min(pt_offs.size, pos + 5)
        if hi_p > lo_p:
            local_shifts[idx_ec] = float(np.median(pt_offs[lo_p:hi_p]))

    # Prepare batched Wav2Vec2 CTC requests for all spoken embedded cues (~1.5s total on RTX GPU!)
    ec_targets: List[Tuple[int, float, float, bool]] = []
    ec_reqs: List[Tuple[float, float, str]] = []
    for idx_ec, ec in enumerate(emb_cues):
        if ec.is_sdh or ec.is_sign:
            ec.refined_start = ec.start
            ec.refined_end = ec.end
            continue
        loc_sh = float(local_shifts[idx_ec])
        approx_s = ec.start + loc_sh
        approx_e = ec.end + loc_sh
        dw = direct_w.get(idx_ec)
        used_direct_w = False
        if dw is not None:
            bw, bsim = dw
            if bsim >= 0.70 and abs((bw.end - bw.start) - (ec.end - ec.start)) <= 1.25 and abs(bw.start - approx_s) <= 2.20:
                approx_s = bw.start
                approx_e = max(approx_s + 0.35, bw.end)
                used_direct_w = True

        prev_e = (emb_cues[idx_ec - 1].end + float(local_shifts[idx_ec - 1])) if idx_ec > 0 else 0.0
        next_s = (emb_cues[idx_ec + 1].start + float(local_shifts[idx_ec + 1])) if idx_ec + 1 < len(emb_cues) else (approx_e + 2.0)
        if used_direct_w:
            w_lo = max(0.0, approx_s - 0.45)
            w_hi = approx_e + 0.45
        else:
            w_lo = max(0.0, max(prev_e - 0.06, approx_s - 0.70))
            w_hi = min(max(approx_e + 0.35, next_s + 0.10), approx_e + 0.85)
        if w_hi <= w_lo + 0.28:
            w_lo = max(0.0, approx_s - 0.40)
            w_hi = approx_e + 0.40

        ec_targets.append((idx_ec, approx_s, approx_e, used_direct_w))
        ec_reqs.append((w_lo, w_hi, ec.clean_text))

    ctc_results = ctc_force_align_batch(
        audio_16k=audio_16k,
        requests=ec_reqs,
        rms_db_100hz=rms_db_100,
        flux_100hz=flux_100,
    )

    for (idx_ec, approx_s, approx_e, used_direct_w), ctc in zip(ec_targets, ctc_results):
        ec = emb_cues[idx_ec]
        if ctc is not None:
            on_s, off_s, fw_conf, lw_conf = ctc
            if fw_conf >= 0.42 and abs(on_s - approx_s) <= 0.85:
                new_s = max(0.0, on_s - EDITORIAL_PREROLL_S)
                new_s = _snap_to_shot_cut(new_s, shot_cuts, 23.976)
                orig_dur = ec.end - ec.start
                min_dur = max(0.80, min(2.4, len(ec.clean_text) / 20.0))
                if lw_conf >= 0.42 and off_s > on_s + 0.15:
                    new_e = max(new_s + min_dur, off_s + 0.14)
                else:
                    new_e = new_s + orig_dur
                ec.refined_start = new_s
                ec.refined_end = new_e
                ec.ctc_conf = fw_conf
                continue
        fb_s = max(0.0, approx_s - (EDITORIAL_PREROLL_S if used_direct_w else 0.0))
        ec.refined_start = fb_s
        ec.refined_end = max(fb_s + 0.4, approx_e)
        ec.ctc_conf = 0.35 if used_direct_w else 0.0

    # Enforce clean non-overlapping >= 70ms gaps on recalibrated embedded cues
    for k in range(len(emb_cues) - 1):
        c_cur = emb_cues[k]
        c_nxt = emb_cues[k + 1]
        if c_cur.refined_end is not None and c_nxt.refined_start is not None:
            if c_cur.refined_end > c_nxt.refined_start - 0.070:
                c_cur.refined_end = max(
                    (c_cur.refined_start or c_cur.start) + 0.35,
                    c_nxt.refined_start - 0.070,
                )

    return True


def export_clean_reference_srt(bundle: ReferenceBundle, out_srt_path: str) -> Optional[str]:
    """Export the acoustically recalibrated reference `.srt` (from embedded cues or Whisper)."""
    lines: List[str] = []

    def _fmt_srt_ts(sec: float) -> str:
        ms_total = max(0, int(round(sec * 1000.0)))
        h = ms_total // 3600000
        rem = ms_total % 3600000
        m = rem // 60000
        rem %= 60000
        s = rem // 1000
        ms = rem % 1000
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    idx = 1
    if bundle.embedded_valid and bundle.embedded_cues:
        for ec in bundle.embedded_cues:
            s = ec.refined_start if ec.refined_start is not None else ec.start
            e = ec.refined_end if ec.refined_end is not None else ec.end
            txt = ec.text.strip()
            if not txt or e <= s:
                continue
            lines.append(f"{idx}\n{_fmt_srt_ts(s)} --> {_fmt_srt_ts(e)}\n{txt}\n")
            idx += 1
    elif bundle.whisper_segments:
        for seg in bundle.whisper_segments:
            s = max(0.0, seg.start - EDITORIAL_PREROLL_S)
            e = max(s + 0.75, seg.end + 0.14)
            txt = seg.text.strip()
            if not txt:
                continue
            lines.append(f"{idx}\n{_fmt_srt_ts(s)} --> {_fmt_srt_ts(e)}\n{txt}\n")
            idx += 1

    if not lines:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_srt_path)), exist_ok=True)
    with open(out_srt_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return out_srt_path


# ---------------------------------------------------------------------------
# Physically Constrained Global Solver (L0 / BIC Potts Exact Dynamic Programming)
# ---------------------------------------------------------------------------

@dataclass
class SemanticAnchor:
    cue_idx: int
    sub_start: float
    sub_end: float
    target_start: float
    target_end: float
    weight: float
    ref_text: str
    ctc_ready: bool = True


def _hough_coarse_hypotheses(
    sub_starts: np.ndarray,
    sub_emb: np.ndarray,
    sub_texts: Sequence[str],
    ref_starts: np.ndarray,
    ref_emb: np.ndarray,
    ref_texts: Sequence[str],
    max_offset_s: float,
    allow_drift: bool,
) -> List[Tuple[float, float]]:
    """Find candidate `(a, b)` hypotheses via cross-lingual semantic Hough voting."""
    if sub_emb.shape[0] == 0 or ref_emb.shape[0] == 0:
        return [(1.0, 0.0)]

    sim_mat = sub_emb @ ref_emb.T  # (N_sub, N_ref)
    # Take top-3 semantic matches per subtitle cue
    k_top = min(3, ref_emb.shape[0])
    top_j = np.argpartition(-sim_mat, k_top - 1, axis=1)[:, :k_top]

    pairs_x: List[float] = []
    pairs_y: List[float] = []
    pairs_w: List[float] = []
    for i in range(sub_emb.shape[0]):
        if len(sub_texts[i]) < 6:
            continue
        for j in top_j[i]:
            sim = float(sim_mat[i, j]) + _cognate_bonus(sub_texts[i], ref_texts[j])
            if sim >= 0.56:
                pairs_x.append(float(sub_starts[i]))
                pairs_y.append(float(ref_starts[j]))
                pairs_w.append((sim - 0.50) ** 2)

    if len(pairs_x) < 6:
        return [(1.0, 0.0)]

    px = np.asarray(pairs_x, dtype=np.float64)
    py = np.asarray(pairs_y, dtype=np.float64)
    pw = np.asarray(pairs_w, dtype=np.float64)

    ratios = [1.0]
    custom_ratios: set = set()
    if allow_drift:
        ratios.extend(
            [
                25.0 / 23.976023976,
                23.976023976 / 25.0,
                24.0 / 23.976023976,
                23.976023976 / 24.0,
                25.0 / 24.0,
                24.0 / 25.0,
            ]
        )
        # Detect arbitrary broadcast time-compression / custom framerate (e.g. NBC/TF1 +1.4%..+3.0% speedup on Blacklist)
        # using medium-span within-act anchor pairs (40s <= dx <= 280s) that do not straddle commercial breaks:
        top1_x: List[float] = []
        top1_y: List[float] = []
        for i_s in range(sub_emb.shape[0]):
            if len(sub_texts[i_s]) < 8:
                continue
            j_best = int(top_j[i_s, int(np.argmax(sim_mat[i_s, top_j[i_s]]))])
            sc_best = float(sim_mat[i_s, j_best]) + _cognate_bonus(sub_texts[i_s], ref_texts[j_best])
            if sc_best >= 0.65 and abs(float(ref_starts[j_best]) - float(sub_starts[i_s])) <= max_offset_s:
                top1_x.append(float(sub_starts[i_s]))
                top1_y.append(float(ref_starts[j_best]))
        if len(top1_x) >= 18:
            tx = np.asarray(top1_x, dtype=np.float64)
            ty = np.asarray(top1_y, dtype=np.float64)
            td = ty - tx
            max_tx = float(np.max(tx))
            pair_mid_x: List[float] = []
            loc_slopes: List[float] = []
            for p_i in range(tx.size):
                for p_j in range(p_i + 2, min(tx.size, p_i + 65)):
                    dx = tx[p_j] - tx[p_i]
                    if dx < 40.0:
                        continue
                    if dx > 280.0:
                        break
                    if abs(td[p_j] - td[p_i]) > 9.5:
                        continue
                    seg_tx = tx[p_i : p_j + 1]
                    seg_td = td[p_i : p_j + 1]
                    pred_td = td[p_i] + (td[p_j] - td[p_i]) * ((seg_tx - tx[p_i]) / dx)
                    if float(np.mean(np.abs(seg_td - pred_td) <= 1.80)) < 0.62:
                        continue
                    sl = (ty[p_j] - ty[p_i]) / dx
                    if 0.950 <= sl <= 1.055:
                        pair_mid_x.append(0.5 * (tx[p_i] + tx[p_j]))
                        loc_slopes.append(sl)
            if len(loc_slopes) >= 16:
                sl_arr = np.asarray(loc_slopes, dtype=np.float64)
                mx_arr = np.asarray(pair_mid_x, dtype=np.float64)
                bin_sl = 0.001
                n_sl_bins = int(round((1.055 - 0.950) / bin_sl)) + 1
                for region_mask in (
                    np.ones(sl_arr.shape[0], dtype=bool),
                    mx_arr <= 0.55 * max_tx,
                    mx_arr >= 0.45 * max_tx,
                ):
                    sl_sub = sl_arr[region_mask]
                    if sl_sub.size < 14:
                        continue
                    sl_bins = np.clip(((sl_sub - 0.950) / bin_sl).astype(np.int32), 0, n_sl_bins - 1)
                    hist_sl = np.convolve(np.bincount(sl_bins, minlength=n_sl_bins), np.array([0.5, 1.0, 0.5]), mode="same")
                    pk_sl = int(np.argmax(hist_sl))
                    a_peak = 0.950 + (pk_sl + 0.5) * bin_sl
                    inliers = sl_sub[np.abs(sl_sub - a_peak) <= 0.0040]
                    if inliers.size >= max(12, int(0.30 * sl_sub.size)):
                        a_scene = round(float(np.median(inliers)), 5)
                        if abs(a_scene - 1.0) >= 0.0030 and all(abs(a_scene - r0) >= 0.0015 for r0 in ratios):
                            ratios.append(a_scene)
                            custom_ratios.add(a_scene)

    bin_w = 0.50
    n_bins = int(math.ceil((2.0 * max_offset_s) / bin_w)) + 4
    by_a_peaks: Dict[float, List[Tuple[float, float]]] = {}

    for a in ratios:
        diffs = py - a * px
        valid = np.abs(diffs) <= max_offset_s
        if not np.any(valid):
            continue
        d_v = diffs[valid]
        w_v = pw[valid]
        bins = np.clip(((d_v + max_offset_s) / bin_w).astype(np.int32), 0, n_bins - 1)
        hist = np.bincount(bins, weights=w_v, minlength=n_bins)
        smooth = np.convolve(hist, np.array([0.5, 1.0, 0.5]), mode="same")
        # Keep top 6 offset peaks for a = 1.0 (and 7 for detected broadcast time-compression + commercial cuts!)
        n_peaks = 6 if abs(a - 1.0) < 1e-6 else (7 if a in custom_ratios else 3)
        temp = smooth.copy()
        pk0_val = float(np.max(temp)) if temp.size > 0 else 0.0
        min_pk_val = max(0.18, 0.04 * pk0_val)
        a_list: List[Tuple[float, float]] = []
        for _ in range(n_peaks):
            pk = int(np.argmax(temp))
            val = float(temp[pk])
            if val <= min_pk_val:
                break
            b_est = -max_offset_s + (pk + 0.5) * bin_w
            inliers = np.abs(d_v - b_est) <= 0.90
            if np.any(inliers):
                b_est = float(np.median(d_v[inliers]))
            reg = 1.0 if abs(a - 1.0) < 1e-6 else 0.90
            a_list.append((val * reg, b_est))
            lo_z = max(0, pk - 8)
            hi_z = min(n_bins, pk + 9)
            temp[lo_z:hi_z] = 0.0

        # Also extract local Cold Open (first 380s) & Finale (last 550s) peaks so wide spreads never clip Act 1 or Act 6!
        if (abs(a - 1.0) < 1e-6 or a in custom_ratios) and px.size >= 12:
            max_px = float(np.max(px))
            for mask_edge in (px <= 380.0, px >= max(400.0, max_px - 550.0)):
                m_comb = valid & mask_edge
                if np.count_nonzero(m_comb) >= 4:
                    de = diffs[m_comb]
                    we = pw[m_comb]
                    be = np.clip(((de + max_offset_s) / bin_w).astype(np.int32), 0, n_bins - 1)
                    he = np.convolve(np.bincount(be, weights=we, minlength=n_bins), np.array([0.5, 1.0, 0.5]), mode="same")
                    pk_e = int(np.argmax(he))
                    if float(he[pk_e]) > 0.04:
                        b_edge = -max_offset_s + (pk_e + 0.5) * bin_w
                        inl_e = np.abs(de - b_edge) <= 0.90
                        if np.any(inl_e):
                            b_edge = float(np.median(de[inl_e]))
                        a_list.append((float(he[pk_e]) * 0.92, b_edge))

        if a_list:
            by_a_peaks[a] = a_list

    if not by_a_peaks:
        return [(1.0, 0.0)]

    # Always evaluate a = 1.0 and detected custom broadcast slopes, plus top remaining non-1.0 speed factors
    selected_as: List[float] = []
    for a_k in by_a_peaks:
        if abs(a_k - 1.0) < 1e-6:
            selected_as.append(a_k)
    custom_present = [a_k for a_k in by_a_peaks if a_k in custom_ratios and abs(a_k - 1.0) >= 1e-6]
    other_as = [a_k for a_k in by_a_peaks if abs(a_k - 1.0) >= 1e-6 and a_k not in custom_ratios]
    other_as.sort(
        key=lambda a_k: sum(sc for sc, _ in sorted(by_a_peaks[a_k], key=lambda x: x[0], reverse=True)[:3]),
        reverse=True,
    )
    non_one = custom_present + other_as
    selected_as.extend(non_one[:5])

    out_hyps: List[Tuple[float, float]] = []
    for a_k in selected_as:
        for _, b_k in by_a_peaks[a_k]:
            out_hyps.append((a_k, b_k))
    return out_hyps or [(1.0, 0.0)]


def _is_mid_sentence_continuation(
    idx: int,
    cues: Sequence[Tuple[float, float, str, bool, bool]],
    gap_max_s: float = 1.80,
) -> bool:
    """Return True if `cues[idx]` is a lowercase continuation of an unfinished sentence on `cues[idx - 1]`."""
    if idx <= 0:
        return False
    s_cur, _, txt_cur, is_sign, is_sdh = cues[idx]
    if is_sign or is_sdh or not txt_cur or not txt_cur[0].islower():
        return False
    _, e_prev, txt_prev, prev_sign, prev_sdh = cues[idx - 1]
    if prev_sign or prev_sdh or not txt_prev:
        return False
    if (s_cur - e_prev) > gap_max_s:
        return False
    tp = txt_prev.rstrip()
    if tp.endswith(("!", "?")) or (tp.endswith(".") and not tp.endswith("...")):
        return False
    return True


def _walkback_split_utterances(
    cue_i: int,
    ref_j: int,
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    ref_units: Sequence[Tuple[float, float, str]],
    scale: float = 1.0,
    gap_tol_s: float = 0.32,
    extra_dur_s: float = 0.65,
    max_dur_diff_s: float = 1.85,
    max_dur_ratio: float = 2.1,
) -> Optional[Tuple[int, float, float, int, float, float]]:
    """Resolve 2-part split subtitle or reference sentences back to true utterance onset.

    Returns `(eff_i, eff_s_start, s_end, eff_j, eff_r_start, r_end)` or `None` if extreme duration mismatch.
    """
    _, s_end, _, _, _ = sub_cues[cue_i]
    s_start = sub_cues[cue_i][0]
    r_s, r_e, _ = ref_units[ref_j]
    r_dur = r_e - r_s

    r_txt_clean = ref_units[ref_j][2]
    ref_is_multi = bool(re.search(r"[.!?…]\s+\S", r_txt_clean))
    eff_i = cue_i
    eff_s_start = s_start
    while eff_i > 0:
        prev_s, prev_e, prev_txt, prev_sign, prev_sdh = sub_cues[eff_i - 1]
        if prev_sign or prev_sdh or (eff_s_start - prev_e) > gap_tol_s:
            break
        starts_lower = bool(sub_cues[eff_i][2]) and sub_cues[eff_i][2][0].islower()
        prev_tp = prev_txt.rstrip()
        prev_ends_sent = prev_tp.endswith(("!", "?")) or (prev_tp.endswith(".") and not prev_tp.endswith("..."))
        if prev_ends_sent and not starts_lower and not ref_is_multi:
            break
        comb_dur = (s_end - prev_s) * scale
        cur_dur = (s_end - eff_s_start) * scale
        if r_dur >= cur_dur + extra_dur_s and abs(comb_dur - r_dur) + 0.25 < abs(cur_dur - r_dur):
            eff_i -= 1
            eff_s_start = prev_s
        elif starts_lower and r_dur >= cur_dur + (extra_dur_s - 0.20) and comb_dur <= r_dur + 0.90:
            eff_i -= 1
            eff_s_start = prev_s
        else:
            break

    sub_is_multi = bool(re.search(r"[.!?…]\s+\S", sub_cues[eff_i][2]))
    eff_j = ref_j
    eff_r_start = r_s
    while eff_j > 0:
        pr_s, pr_e, pr_txt = ref_units[eff_j - 1]
        r_starts_lower = bool(ref_units[eff_j][2]) and ref_units[eff_j][2][0].islower()
        pr_tp = pr_txt.rstrip()
        pr_ends_sent = pr_tp.endswith(("!", "?")) or (pr_tp.endswith(".") and not pr_tp.endswith("..."))
        eff_gap_tol = max(gap_tol_s, 0.72) if (not pr_ends_sent and r_starts_lower) else gap_tol_s
        if (eff_r_start - pr_e) > eff_gap_tol:
            break
        if pr_ends_sent and not r_starts_lower and not sub_is_multi:
            break
        comb_r_dur = r_e - pr_s
        cur_r_dur = r_e - eff_r_start
        s_total_dur = (s_end - eff_s_start) * scale
        req_extra = max(0.30, extra_dur_s - 0.30) if (sub_is_multi or (not pr_ends_sent and r_starts_lower)) else extra_dur_s
        if s_total_dur >= cur_r_dur + req_extra and abs(comb_r_dur - s_total_dur) + 0.25 < abs(cur_r_dur - s_total_dur):
            eff_j -= 1
            eff_r_start = pr_s
        else:
            break

    eff_r_end = r_e
    eff_j_end = ref_j
    if sub_is_multi:
        while eff_j_end + 1 < len(ref_units):
            nr_s, nr_e, _ = ref_units[eff_j_end + 1]
            if (nr_s - eff_r_end) > (gap_tol_s + 0.12):
                break
            comb_r_dur = nr_e - eff_r_start
            cur_r_dur = eff_r_end - eff_r_start
            s_total_dur = (s_end - eff_s_start) * scale
            if s_total_dur >= cur_r_dur + extra_dur_s and abs(comb_r_dur - s_total_dur) + 0.25 < abs(cur_r_dur - s_total_dur):
                eff_j_end += 1
                eff_r_end = nr_e
            else:
                break

    final_s_dur = (s_end - eff_s_start) * scale
    final_r_dur = eff_r_end - eff_r_start
    if abs(final_s_dur - final_r_dur) > max_dur_diff_s and max(final_s_dur, final_r_dur) / max(0.3, min(final_s_dur, final_r_dur)) > max_dur_ratio:
        return None
    return (eff_i, eff_s_start, s_end, eff_j, eff_r_start, eff_r_end)


def _collect_anchors_for_scale(
    a: float,
    coarse_bs: Sequence[float],
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    sub_emb: np.ndarray,
    ref_units: Sequence[Tuple[float, float, str]],
    ref_emb: np.ndarray,
    search_radius_s: float = 35.0,
) -> List[SemanticAnchor]:
    """Match each spoken subtitle cue to its highest-confidence semantic+temporal reference unit.

    Handles split-sentence continuation cues (e.g. a long English utterance split into 2 back-to-back
    French subtitle cards) by walking back to the true sentence-onset cue and deduplicating many-to-one
    matches so second-half fragments never inject negative timing bias.
    """
    ref_starts = np.asarray([r[0] for r in ref_units], dtype=np.float64)
    raw_matches: List[Tuple[int, int, SemanticAnchor]] = []
    min_b = min(coarse_bs) - search_radius_s
    max_b = max(coarse_bs) + search_radius_s
    recap_raw_end_s = -1.0
    if any(sub_cues[k][0] < 35.0 and _RECAP_RE.search(sub_cues[k][2]) for k in range(min(10, len(sub_cues)))):
        recap_raw_end_s = sub_cues[0][1]
        for r_k in range(1, len(sub_cues)):
            if sub_cues[r_k][0] > 75.0 or (sub_cues[r_k][0] - sub_cues[r_k - 1][1]) >= 4.5:
                break
            recap_raw_end_s = sub_cues[r_k][1]

    for i, (s_start, s_end, s_clean, is_sign, is_sdh) in enumerate(sub_cues):
        if is_sdh or is_sign or len(s_clean) < 3:
            continue
        t_lo = a * s_start + min_b
        t_hi = a * s_start + max_b
        if recap_raw_end_s > 0.0 and s_start <= recap_raw_end_s:
            t_hi = min(t_hi, 135.0)
            if t_hi <= max(0.0, t_lo):
                continue
        j0 = max(0, int(np.searchsorted(ref_starts, t_lo)) - 1)
        j1 = min(len(ref_units), int(np.searchsorted(ref_starts, t_hi)) + 2)
        if j1 <= j0:
            continue

        sims = sub_emb[i] @ ref_emb[j0:j1].T
        best_score = -1.0
        best_j = -1
        second_score = -1.0
        for rel_j, raw_sim in enumerate(sims):
            j = j0 + rel_j
            r_s, r_e, r_txt = ref_units[j]
            if recap_raw_end_s > 0.0 and s_start <= recap_raw_end_s and r_s > 135.0:
                continue
            if min(len(s_clean), len(r_txt)) <= 3 and max(len(s_clean), len(r_txt)) >= 7:
                continue
            sc = float(raw_sim) + _cognate_bonus(s_clean, r_txt)
            # Mild proximity prior to known coarse offsets + smooth tie-breaker for repeated short phrases
            dist_b = min(abs((r_s - a * s_start) - cb) for cb in coarse_bs)
            if dist_b <= 1.2:
                sc += 0.05
            elif dist_b <= 6.0:
                sc += 0.02 * (1.0 - (dist_b - 1.2) / 4.8)
            sc -= 0.0006 * min(45.0, dist_b)
            if sc > best_score:
                second_score = best_score
                best_score = sc
                best_j = j
            elif sc > second_score:
                second_score = sc

        margin = best_score - max(0.0, second_score)
        if best_j >= 0 and (best_score >= 0.62 or (best_score >= 0.54 and margin >= 0.10)):
            walked = _walkback_split_utterances(
                cue_i=i,
                ref_j=best_j,
                sub_cues=sub_cues,
                ref_units=ref_units,
                scale=a,
                gap_tol_s=0.32,
                extra_dur_s=0.65,
                max_dur_diff_s=1.85,
                max_dur_ratio=2.1,
            )
            if walked is None:
                continue
            eff_i, eff_s_start, eff_s_end, eff_j, eff_r_start, eff_r_end = walked
            if eff_i == i and _is_mid_sentence_continuation(i, sub_cues):
                continue
            eff_clean = sub_cues[eff_i][2]
            ref_b_txt = ref_units[best_j][2]
            ref_span_matched = (eff_j != best_j) or (eff_r_end > ref_units[best_j][1] + 0.05)
            if (
                not ref_span_matched
                and re.search(r"[.!?…]\s+\S", eff_clean)
                and (
                    (len(ref_b_txt) < 0.60 * len(eff_clean) and len(eff_clean) >= 22)
                    or (
                        not re.search(r"[.!?…]\s+\S", ref_b_txt)
                        and len(ref_b_txt) < 0.78 * len(eff_clean)
                        and len(eff_clean) >= 18
                    )
                )
            ):
                continue
            w = max(0.15, (best_score - 0.48) * (1.0 + min(0.5, margin * 2.0)))
            raw_matches.append(
                (
                    eff_i,
                    eff_j,
                    SemanticAnchor(
                        cue_idx=eff_i,
                        sub_start=eff_s_start,
                        sub_end=eff_s_end,
                        target_start=eff_r_start,
                        target_end=eff_r_end,
                        weight=w,
                        ref_text=ref_units[best_j][2],
                    ),
                )
            )

    # Deduplicate many-to-one matches: keep highest-weight semantic match per reference utterance eff_j
    by_j: Dict[int, Tuple[int, SemanticAnchor]] = {}
    for eff_i, eff_j, anc in raw_matches:
        if eff_j not in by_j or anc.weight > by_j[eff_j][1].weight:
            by_j[eff_j] = (eff_i, anc)
    by_i: Dict[int, SemanticAnchor] = {}
    for eff_i, anc in by_j.values():
        if eff_i not in by_i or anc.weight > by_i[eff_i].weight:
            by_i[eff_i] = anc
    return [by_i[k] for k in sorted(by_i.keys())]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    if values.size == 1:
        return float(values[0])
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(v_s[min(idx, v_s.size - 1)])


def _fit_regularized_act_affine(
    a_base: float,
    x_sl: np.ndarray,
    r_sl: np.ndarray,
    w_sl: np.ndarray,
    b_const: float,
    cost_const: float,
) -> Tuple[float, float, float, float]:
    """Fit a regularized weighted-Huber linear drift delta `(da, x_mid, b_lin, cost)` within one act."""
    cnt = x_sl.size
    x_mid = 0.5 * float(x_sl[0] + x_sl[-1])
    span_x = float(x_sl[-1] - x_sl[0])
    if cnt < 10 or span_x < 90.0:
        return 0.0, x_mid, b_const, cost_const
    x_c = x_sl - x_mid
    q = max(3, cnt // 3)
    dx_lr = _weighted_median(x_c[-q:], w_sl[-q:]) - _weighted_median(x_c[:q], w_sl[:q])
    if dx_lr < 45.0:
        return 0.0, x_mid, b_const, cost_const
    da = (_weighted_median(r_sl[-q:], w_sl[-q:]) - _weighted_median(r_sl[:q], w_sl[:q])) / dx_lr
    da = float(np.clip(da, 0.968 - a_base, 1.045 - a_base))
    for _ in range(2):
        b_lin = _weighted_median(r_sl - da * x_c, w_sl)
        resid = r_sl - (da * x_c + b_lin)
        abs_r = np.abs(resid)
        w_h = w_sl / np.maximum(0.20, abs_r)
        if np.count_nonzero(abs_r <= 0.90) >= max(6, int(0.65 * cnt)):
            w_h = np.where(abs_r <= 1.50, w_h, 0.0)
        sw = float(np.sum(w_h))
        if sw <= 1e-6:
            break
        x_bar = float(np.sum(w_h * x_c)) / sw
        r_bar = float(np.sum(w_h * r_sl)) / sw
        denom = float(np.sum(w_h * (x_c - x_bar) ** 2))
        if denom <= 1e-6:
            break
        da = float(np.sum(w_h * (x_c - x_bar) * (r_sl - r_bar))) / denom
        da = float(np.clip(da, 0.968 - a_base, 1.045 - a_base))
    b_lin = _weighted_median(r_sl - da * x_c, w_sl)
    if abs(da) < 0.0018 or abs(da * span_x) < 0.55:
        return 0.0, x_mid, b_const, cost_const
    raw_lin_cost = float(np.sum(w_sl * np.minimum(2.50, np.abs(r_sl - (da * x_c + b_lin)))))
    reg_lin_cost = raw_lin_cost + 0.65
    if reg_lin_cost < cost_const - 0.35:
        return da, x_mid, b_lin, reg_lin_cost
    return 0.0, x_mid, b_const, cost_const


def _solve_l0_potts_offsets(
    a: float,
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    anchors: Sequence[SemanticAnchor],
    chapters_s: Sequence[float],
    black_cuts_s: Sequence[float],
    allow_act_affine: bool = False,
    return_meta: bool = False,
) -> Any:
    """Exact L0-penalized piecewise-constant (or regularized per-act affine) offset solver over anchors.

    Returns `(per_cue_b, num_breaks_K)` (or `(per_cue_b, num_breaks_K, (split_cues, used_affine))` when `return_meta=True`).
    Guarantees K = 0 (zero internal wobble!) on continuous Blu-ray / WEB-DL masters,
    and places jumps ONLY at physical cuts / silence boundaries when strongly justified.
    """
    n_cues = len(sub_cues)
    if not anchors:
        z = np.zeros(n_cues, dtype=np.float64)
        return (z, 0, ([0], False)) if return_meta else (z, 0)

    m = len(anchors)
    res = np.asarray([anc.target_start - a * anc.sub_start for anc in anchors], dtype=np.float64)
    wts = np.asarray([anc.weight for anc in anchors], dtype=np.float64)
    a_starts = np.asarray([anc.sub_start for anc in anchors], dtype=np.float64)
    a_ends = np.asarray([anc.sub_end for anc in anchors], dtype=np.float64)

    # 1. Evaluate H_0 (Single global continuous master: K = 0 breaks)
    b_global = _weighted_median(res, wts)
    abs_dev = np.abs(res - b_global)
    inlier_frac = float(np.sum(wts[abs_dev <= 0.48]) / np.maximum(1e-9, np.sum(wts)))

    # Check if there is ANY contiguous window of >= 6 anchors (or >= 3 in Cold Open / Epilogue)
    # with median shift >= 0.72s from b_global
    has_real_step = False
    win = min(8, max(4, m // 8))
    if m >= win * 2:
        for k in range(0, m - win + 1):
            loc_med = _weighted_median(res[k : k + win], wts[k : k + win])
            if abs(loc_med - b_global) >= 0.72 and np.sum(wts[k : k + win]) >= 1.2:
                has_real_step = True
                break
    if not has_real_step and m >= 8:
        for k in list(range(0, min(8, m - 3))) + list(range(max(0, m - 6), m - 2)):
            loc_med = _weighted_median(res[k : k + 3], wts[k : k + 3])
            if abs(loc_med - b_global) >= 0.72 and np.sum(wts[k : k + 3]) >= 0.70:
                has_real_step = True
                break

    if inlier_frac >= 0.88 and not has_real_step:
        arr0 = np.full(n_cues, b_global, dtype=np.float64)
        return (arr0, 0, ([0], False)) if return_meta else (arr0, 0)

    # 2. Identify physically valid break indices between anchor k-1 and k
    phys_cuts = sorted(set([round(c, 2) for c in chapters_s] + [round(c, 2) for c in black_cuts_s]))
    can_break = np.zeros(m, dtype=bool)
    break_pen = np.full(m, 1e9, dtype=np.float64)
    # Bounded local transition penalty (never grows unboundedly on verbose 900-cue episodes!)
    base_penalty = min(2.80, max(1.55, 0.012 * float(np.sum(wts))))

    for k in range(1, m):
        sub_gap = a_starts[k] - a_ends[k - 1]
        if sub_gap < 0.85 and a_starts[k] > 420.0:
            continue
        vid_gap_lo = anchors[k - 1].target_end - 12.0
        vid_gap_hi = anchors[k].target_start + 12.0
        if vid_gap_hi < vid_gap_lo:
            vid_gap_lo, vid_gap_hi = vid_gap_hi, vid_gap_lo
        near_phys = any(vid_gap_lo <= pc <= vid_gap_hi for pc in phys_cuts)
        is_cold_open_gap = (a_starts[k] <= 210.0 and sub_gap >= 15.0) or (
            a_starts[k] >= max(300.0, float(a_ends[-1]) - 180.0) and sub_gap >= 15.0
        )
        is_intro_boundary = a_starts[k] <= 180.0 and sub_gap >= 3.0
        if is_cold_open_gap:
            can_break[k] = True
            break_pen[k] = 0.35
        elif near_phys or is_intro_boundary:
            can_break[k] = True
            break_pen[k] = base_penalty * 0.72
        elif sub_gap >= 1.50:
            can_break[k] = True
            break_pen[k] = base_penalty * 1.10

    cand_breaks = [0] + [k for k in range(1, m) if can_break[k]] + [m]
    n_seg = len(cand_breaks) - 1
    if n_seg <= 1:
        arr0 = np.full(n_cues, b_global, dtype=np.float64)
        return (arr0, 0, ([0], False)) if return_meta else (arr0, 0)

    # Exact 2D dynamic programming over candidate break indices with strict video-time causality
    B = len(cand_breaks)
    seg_valid = np.zeros((B, B), dtype=bool)
    seg_da = np.zeros((B, B), dtype=np.float64)
    seg_xm = np.zeros((B, B), dtype=np.float64)
    seg_b = np.zeros((B, B), dtype=np.float64)
    seg_cost = np.full((B, B), 1e18, dtype=np.float64)
    seg_vid_s = np.zeros((B, B), dtype=np.float64)
    seg_vid_e = np.zeros((B, B), dtype=np.float64)
    seg_b_s = np.zeros((B, B), dtype=np.float64)
    seg_b_e = np.zeros((B, B), dtype=np.float64)

    for j in range(1, B):
        end_a = cand_breaks[j]
        for i in range(0, j):
            start_a = cand_breaks[i]
            cnt = end_a - start_a
            is_edge_act = (start_a == 0) or (end_a == m)
            min_cnt = 2 if is_edge_act else 6
            if cnt < min_cnt and not (i == 0 and j == B - 1):
                continue
            if not is_edge_act and (a_ends[end_a - 1] - a_starts[start_a]) < 28.0:
                continue
            r_sl = res[start_a:end_a]
            w_sl = wts[start_a:end_a]
            b_const = _weighted_median(r_sl, w_sl)
            cost_const = float(np.sum(w_sl * np.minimum(2.50, np.abs(r_sl - b_const))))
            xm_mid = 0.5 * float(a_starts[start_a] + a_starts[end_a - 1])
            if allow_act_affine:
                da_ij, xm_ij, b_ij, cost_ij = _fit_regularized_act_affine(
                    a, a_starts[start_a:end_a], r_sl, w_sl, b_const, cost_const
                )
            else:
                da_ij, xm_ij, b_ij, cost_ij = 0.0, xm_mid, b_const, cost_const
            x_s = float(a_starts[start_a])
            x_e = float(a_ends[end_a - 1])
            b_at_s = da_ij * (x_s - xm_ij) + b_ij
            b_at_e = da_ij * (x_e - xm_ij) + b_ij
            seg_valid[i, j] = True
            seg_da[i, j] = da_ij
            seg_xm[i, j] = xm_ij
            seg_b[i, j] = b_ij
            seg_cost[i, j] = cost_ij
            seg_b_s[i, j] = b_at_s
            seg_b_e[i, j] = b_at_e
            seg_vid_s[i, j] = a * x_s + b_at_s
            seg_vid_e[i, j] = a * x_e + b_at_e

    dp_edge = np.full((B, B), 1e18, dtype=np.float64)
    prev_p = np.full((B, B), -1, dtype=np.int32)
    for j in range(1, B):
        if seg_valid[0, j]:
            dp_edge[0, j] = seg_cost[0, j]

    for i in range(1, B - 1):
        valid_p = np.flatnonzero(dp_edge[:i, i] < 1e17)
        if valid_p.size == 0:
            continue
        p_costs = dp_edge[valid_p, i]
        p_vid_e = seg_vid_e[valid_p, i]
        p_b_e = seg_b_e[valid_p, i]
        pen_i = break_pen[cand_breaks[i]]
        for j in range(i + 1, B):
            if not seg_valid[i, j]:
                continue
            causal_ok = (seg_vid_s[i, j] >= p_vid_e - 0.15) & (np.abs(seg_b_s[i, j] - p_b_e) <= 150.0)
            if not np.any(causal_ok):
                continue
            cand_p_idx = valid_p[causal_ok]
            cand_p_costs = p_costs[causal_ok]
            best_rel = int(np.argmin(cand_p_costs))
            dp_edge[i, j] = float(cand_p_costs[best_rel]) + seg_cost[i, j] + pen_i
            prev_p[i, j] = int(cand_p_idx[best_rel])

    best_last_i = int(np.argmin(dp_edge[: B - 1, B - 1]))
    if dp_edge[best_last_i, B - 1] >= 1e17:
        arr0 = np.full(n_cues, b_global, dtype=np.float64)
        return (arr0, 0, ([0], False)) if return_meta else (arr0, 0)

    # Backtrack optimal causal acts
    acts: List[Tuple[int, int, float, float, float]] = []
    cur_i, cur_j = best_last_i, B - 1
    while cur_i >= 0:
        acts.append(
            (
                cand_breaks[cur_i],
                cand_breaks[cur_j],
                float(seg_da[cur_i, cur_j]),
                float(seg_xm[cur_i, cur_j]),
                float(seg_b[cur_i, cur_j]),
            )
        )
        nxt_i = int(prev_p[cur_i, cur_j])
        cur_j = cur_i
        cur_i = nxt_i
    acts.reverse()

    # Merge adjacent acts whose offsets & slopes align seamlessly at the boundary
    merged: List[Tuple[int, int, float, float, float]] = []
    for s_a, e_a, da_val, xm_val, b_val in acts:
        if merged:
            ps, pe, p_da, p_xm, p_b = merged[-1]
            x_bnd = 0.5 * float(a_ends[pe - 1] + a_starts[s_a])
            val_right = da_val * (x_bnd - xm_val) + b_val
            val_left = p_da * (x_bnd - p_xm) + p_b
            merge_tol = 0.18 if (a_starts[s_a] - a_ends[pe - 1]) >= 15.0 else 0.32
            if abs(val_right - val_left) < merge_tol and abs(da_val - p_da) < 0.0020:
                r_comb = res[ps:e_a]
                w_comb = wts[ps:e_a]
                c_b = _weighted_median(r_comb, w_comb)
                if allow_act_affine:
                    c_cost = float(np.sum(w_comb * np.minimum(2.50, np.abs(r_comb - c_b))))
                    m_da, m_xm, m_b, _ = _fit_regularized_act_affine(a, a_starts[ps:e_a], r_comb, w_comb, c_b, c_cost)
                else:
                    m_da = 0.0
                    m_xm = 0.5 * float(a_starts[ps] + a_starts[e_a - 1])
                    m_b = c_b
                merged[-1] = (ps, e_a, m_da, m_xm, m_b)
                continue
        merged.append((s_a, e_a, da_val, xm_val, b_val))

    # Map act offsets onto all subtitle cues, placing step transitions strictly inside the largest inter-cue gap!
    split_cues: List[int] = [0]
    for k_act in range(len(merged) - 1):
        end_a = merged[k_act][1]
        start_next_a = merged[k_act + 1][0]
        c_left = anchors[end_a - 1].cue_idx
        c_right = anchors[start_next_a].cue_idx
        if c_right <= c_left + 1:
            split_cue = c_right
        else:
            best_gap = -1.0
            split_cue = c_right
            for c in range(c_left + 1, c_right + 1):
                g = sub_cues[c][0] - sub_cues[c - 1][1]
                if g > best_gap:
                    best_gap = g
                    split_cue = c
        split_cues.append(max(split_cues[-1], split_cue))

    bounds = split_cues + [n_cues]
    cue_b = np.zeros(n_cues, dtype=np.float64)
    for k_act, (_, _, da_k, xm_k, b_k) in enumerate(merged):
        c_lo = bounds[k_act]
        c_hi = bounds[k_act + 1]
        if c_hi > c_lo:
            if abs(da_k) > 1e-9:
                s_raw_arr = np.asarray([sub_cues[c][0] for c in range(c_lo, c_hi)], dtype=np.float64)
                cue_b[c_lo:c_hi] = da_k * (s_raw_arr - xm_k) + b_k
            else:
                cue_b[c_lo:c_hi] = b_k

    used_affine = any(abs(m_act[2]) >= 0.0018 for m_act in merged)
    n_breaks = max(0, len(merged) - 1)
    if return_meta:
        return cue_b, n_breaks, (split_cues, used_affine)
    return cue_b, n_breaks


def _is_act_step_jump(
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    cue_b: np.ndarray,
    idx_prev: int,
    idx_cur: int,
) -> bool:
    dx = max(0.0, sub_cues[idx_cur][0] - sub_cues[idx_prev][0])
    return abs(float(cue_b[idx_cur]) - float(cue_b[idx_prev])) > (0.32 + 0.045 * dx)


def _build_win_offsets_from_cue_b(
    keep_indices: Sequence[int],
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    cue_b: np.ndarray,
    split_cues: Optional[Sequence[int]] = None,
) -> List[Tuple[float, float, float, float]]:
    """Build per-act window offset summaries without splitting continuous affine-sloped acts."""
    if not keep_indices:
        return []
    win_offsets: List[Tuple[float, float, float, float]] = []
    if split_cues and len(split_cues) >= 1:
        bounds = list(split_cues) + [len(sub_cues)]
        for k_b in range(len(bounds) - 1):
            c_lo, c_hi = bounds[k_b], bounds[k_b + 1]
            seg_kept = [c_i for c_i in keep_indices if c_lo <= c_i < c_hi]
            if seg_kept:
                win_offsets.append(
                    (
                        sub_cues[seg_kept[0]][0],
                        sub_cues[seg_kept[-1]][1],
                        float(cue_b[seg_kept[0]]),
                        0.95,
                    )
                )
        if win_offsets:
            return win_offsets

    run_s = keep_indices[0]
    for pos in range(1, len(keep_indices) + 1):
        is_break = (
            pos == len(keep_indices)
            or _is_act_step_jump(sub_cues, cue_b, keep_indices[pos - 1], keep_indices[pos])
        )
        if is_break:
            end_i = keep_indices[pos - 1]
            win_offsets.append(
                (
                    sub_cues[run_s][0],
                    sub_cues[end_i][1],
                    float(cue_b[run_s]),
                    0.95,
                )
            )
            if pos < len(keep_indices):
                run_s = keep_indices[pos]
    return win_offsets


_STD_FPS_RATIOS: Tuple[float, ...] = (
    25.0 / 23.976023976,
    23.976023976 / 25.0,
    24.0 / 23.976023976,
    23.976023976 / 24.0,
    25.0 / 24.0,
    24.0 / 25.0,
)


@dataclass
class SyncAuditReport:
    """Detailed window-by-window semantic and acoustic verification of synced subtitles."""

    status: str  # "OK" or "WARN"
    anchors_checked: int
    max_window_abs_err_s: float
    worst_window_time_s: float
    worst_window_signed_err_s: float
    p90_abs_err_s: float
    bad_windows: List[Tuple[float, float, float, int]]
    staircase_pathology: bool
    ghost_cue_indices: List[int]
    uncovered_speech_s: float
    uncovered_at_s: float
    audit_anchors: List[Tuple[int, int, float, float, float, float]]


def _extract_cues_from_events(
    events: Sequence[Any],
) -> Tuple[List[Any], List[Tuple[float, float, str, bool, bool]]]:
    """Filter watermark/comment events and return `(valid_events, sub_cues)` tuples."""
    valid_events: List[Any] = []
    sub_cues: List[Tuple[float, float, str, bool, bool]] = []
    for ev in events:
        if getattr(ev, "is_comment", False):
            continue
        raw_t = getattr(ev, "text", "") or getattr(ev, "plaintext", "") or ""
        plain_t = _strip_tags(raw_t)
        if _CREDITS_NOISE_RE.search(plain_t):
            continue
        s_t = ev.start / 1000.0
        e_t = ev.end / 1000.0
        if e_t <= s_t:
            e_t = s_t + 0.5
        is_sign = _is_visual_sign(raw_t)
        is_sdh = (not is_sign) and vad.is_pure_sdh_non_speech(raw_t)
        clean_t = _clean_spoken_text(raw_t)
        valid_events.append(ev)
        sub_cues.append((s_t, e_t, clean_t, is_sign, is_sdh))
    return valid_events, sub_cues


def _match_synced_cues_to_ref(
    synced_cues: Sequence[Tuple[float, float, str, bool, bool]],
    sub_emb: np.ndarray,
    sub_emb_indices: Sequence[int],
    ref_units: Sequence[Tuple[float, float, str]],
    ref_emb: np.ndarray,
    search_radius_s: float = 12.0,
) -> List[Tuple[int, int, float, float, float, float]]:
    """Match already-synced spoken cues against reference utterances within `±search_radius_s`.

    Returns sorted list of `(pos_in_synced, orig_cue_idx, syn_start_s, ref_start_s, signed_err_s, weight)`.
    """
    if not synced_cues or not ref_units or sub_emb.shape[0] == 0 or ref_emb.shape[0] == 0:
        return []

    ref_starts = np.asarray([r[0] for r in ref_units], dtype=np.float64)
    raw_matches: List[Tuple[int, int, float, float, float]] = []

    for pos, (syn_s, syn_e, s_clean, is_sign, is_sdh) in enumerate(synced_cues):
        if is_sdh or is_sign or len(s_clean) < 4:
            continue
        emb_idx = sub_emb_indices[pos]
        j0 = max(0, int(np.searchsorted(ref_starts, syn_s - search_radius_s)) - 1)
        j1 = min(len(ref_units), int(np.searchsorted(ref_starts, syn_s + search_radius_s)) + 2)
        if j1 <= j0:
            continue

        sims = sub_emb[emb_idx] @ ref_emb[j0:j1].T
        best_sc = -1.0
        best_j = -1
        second_sc = -1.0
        for rel_j, raw_sim in enumerate(sims):
            j = j0 + rel_j
            r_s, _, r_txt = ref_units[j]
            sc = float(raw_sim) + _cognate_bonus(s_clean, r_txt) - 0.006 * abs(r_s - syn_s)
            if sc > best_sc:
                second_sc = best_sc
                best_sc = sc
                best_j = j
            elif sc > second_sc:
                second_sc = sc

        margin = best_sc - max(0.0, second_sc)
        if best_j >= 0 and (best_sc >= 0.62 or (best_sc >= 0.56 and margin >= 0.10)):
            walked = _walkback_split_utterances(
                cue_i=pos,
                ref_j=best_j,
                sub_cues=synced_cues,
                ref_units=ref_units,
                scale=1.0,
                gap_tol_s=0.35,
                extra_dur_s=0.60,
                max_dur_diff_s=2.0,
                max_dur_ratio=2.2,
            )
            if walked is None:
                continue
            eff_pos, eff_syn_s, _, eff_j, eff_r_s, eff_r_e = walked
            if eff_pos == pos and _is_mid_sentence_continuation(pos, synced_cues):
                continue
            eff_clean = synced_cues[eff_pos][2]
            ref_b_txt = ref_units[best_j][2]
            ref_span_matched = (eff_j != best_j) or (eff_r_e > ref_units[best_j][1] + 0.05)
            if (
                not ref_span_matched
                and re.search(r"[.!?…]\s+\S", eff_clean)
                and (
                    (len(ref_b_txt) < 0.60 * len(eff_clean) and len(eff_clean) >= 22)
                    or (
                        not re.search(r"[.!?…]\s+\S", ref_b_txt)
                        and len(ref_b_txt) < 0.78 * len(eff_clean)
                        and len(eff_clean) >= 18
                    )
                )
            ):
                continue
            w = max(0.15, (best_sc - 0.48) * (1.0 + min(0.5, margin * 2.0)))
            raw_matches.append((eff_pos, eff_j, eff_syn_s, eff_r_s, w))

    # Deduplicate many-to-one in both directions (prefer closest temporal alignment & highest confidence)
    by_j: Dict[int, Tuple[int, float, float, float, float]] = {}
    for eff_pos, eff_j, eff_syn_s, eff_r_s, w in raw_matches:
        rank_sc = w - 0.015 * abs(eff_syn_s - eff_r_s)
        if eff_j not in by_j or rank_sc > by_j[eff_j][4]:
            by_j[eff_j] = (eff_pos, eff_syn_s, eff_r_s, w, rank_sc)

    by_pos: Dict[int, Tuple[int, float, float, float, float]] = {}
    for eff_pos, eff_syn_s, eff_r_s, w, _ in by_j.values():
        if eff_pos not in by_pos or w > by_pos[eff_pos][4]:
            by_pos[eff_pos] = (sub_emb_indices[eff_pos], eff_syn_s, eff_r_s, eff_syn_s - eff_r_s, w)

    return [
        (pos, orig_i, syn_s, ref_s, err_s, w)
        for pos, (orig_i, syn_s, ref_s, err_s, w) in sorted(by_pos.items())
    ]


def _coherent_window_error(errs_w: np.ndarray, wts_w: np.ndarray) -> float:
    """Compute smooth coherent window shift (mid-quantile of q35 and q50 in the median's direction).

    Avoids knife-edge false positives when ~50% of anchors in a sparse window sit near 0.00s and
    ~50% have clause-split jitter, while preserving genuine scene shifts (where >=65% of weight
    moves in the same direction) and large half-window jumps.
    """
    if errs_w.size == 0:
        return 0.0
    med_err = _weighted_median(errs_w, wts_w)
    if errs_w.size <= 2 or abs(med_err) <= 0.15:
        return med_err
    sgn = 1.0 if med_err >= 0.0 else -1.0
    s_errs = errs_w * sgn
    order = np.argsort(s_errs)
    s_sorted = s_errs[order]
    w_sorted = np.maximum(1e-6, wts_w[order])
    cum_w = np.cumsum(w_sorted)
    idx_35 = int(np.searchsorted(cum_w, 0.35 * float(cum_w[-1])))
    idx_35 = min(max(0, idx_35), s_sorted.size - 1)
    q35 = float(s_sorted[idx_35])
    return sgn * (0.5 * (abs(med_err) + max(0.0, q35)))


def _evaluate_audit_windows(
    audit_anchors: Sequence[Tuple[int, int, float, float, float, float]],
    duration_s: float,
) -> Tuple[float, float, float, float, List[Tuple[float, float, float, int]]]:
    """Compute sliding-60s + edge window error statistics across post-sync semantic anchors."""
    if not audit_anchors:
        return 0.0, 0.0, 0.0, 0.0, []

    t_pts = np.asarray([a[2] for a in audit_anchors], dtype=np.float64)
    errs = np.asarray([a[4] for a in audit_anchors], dtype=np.float64)
    wts = np.asarray([a[5] for a in audit_anchors], dtype=np.float64)
    p90_abs_err_s = float(np.percentile(np.abs(errs), 90))

    eval_windows: List[Tuple[float, float, float, int]] = []
    total_span = max(duration_s, float(np.max(t_pts)))
    w_start = 0.0
    while w_start <= max(0.0, total_span - 20.0):
        w_end = w_start + 60.0
        mask = (t_pts >= w_start) & (t_pts <= w_end)
        cnt = int(np.count_nonzero(mask))
        if cnt >= 4 and float(np.sum(wts[mask])) >= 0.80:
            med_err = _coherent_window_error(errs[mask], wts[mask])
            eval_windows.append((w_start, w_end, med_err, cnt))
        w_start += 20.0

    # Dedicated First-8 and Last-8 anchor checks so Cold Open and Final Scene never hide inside sparse edges
    if len(audit_anchors) >= 3:
        # Also detect an isolated cold-open mini-scene (2..5 anchors before a >= 15s music/silence gap)
        for k_sc in range(2, min(6, len(audit_anchors))):
            if (
                (t_pts[k_sc] - t_pts[k_sc - 1]) >= 15.0
                and float(t_pts[k_sc - 1]) <= 110.0
                and float(np.sum(wts[:k_sc])) >= 0.35
            ):
                med_sc = _coherent_window_error(errs[:k_sc], wts[:k_sc])
                eval_windows.append((float(t_pts[0]), float(t_pts[k_sc - 1]), med_sc, k_sc))
                break
        k_head = min(8, len(audit_anchors))
        if k_head >= 3 and float(np.sum(wts[:k_head])) >= 0.65:
            med_head = _coherent_window_error(errs[:k_head], wts[:k_head])
            eval_windows.append((float(t_pts[0]), float(t_pts[k_head - 1]), med_head, k_head))
        lo_tail = max(0, len(audit_anchors) - 8)
        cnt_tail = len(audit_anchors) - lo_tail
        if cnt_tail >= 3 and float(np.sum(wts[lo_tail:])) >= 0.65:
            med_tail = _coherent_window_error(errs[lo_tail:], wts[lo_tail:])
            eval_windows.append((float(t_pts[lo_tail]), float(t_pts[-1]), med_tail, cnt_tail))

    if not eval_windows:
        return 0.0, 0.0, 0.0, p90_abs_err_s, []

    worst_w = max(eval_windows, key=lambda w: abs(w[2]))
    max_window_abs_err_s = abs(worst_w[2])
    worst_window_time_s = 0.5 * (worst_w[0] + worst_w[1])
    worst_window_signed_err_s = worst_w[2]
    bad_windows = [w for w in eval_windows if abs(w[2]) > 0.45]
    return (
        max_window_abs_err_s,
        worst_window_time_s,
        worst_window_signed_err_s,
        p90_abs_err_s,
        bad_windows,
    )


def audit_post_sync(
    out_events: Sequence[Any],
    keep_indices: Sequence[int],
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    sub_emb: np.ndarray,
    ref_units: Sequence[Tuple[float, float, str]],
    ref_emb: np.ndarray,
    vad_100hz: np.ndarray,
    speed_a: float,
    cue_b: np.ndarray,
    k_breaks: int,
    duration_s: float,
    check_uncovered: bool = True,
) -> SyncAuditReport:
    """Verify synchronized subtitles window-by-window against semantic & acoustic ground truth."""
    synced_cues: List[Tuple[float, float, str, bool, bool]] = []
    for pos, orig_i in enumerate(keep_indices):
        syn_s = out_events[pos].start / 1000.0
        syn_e = out_events[pos].end / 1000.0
        _, _, s_clean, is_sign, is_sdh = sub_cues[orig_i]
        synced_cues.append((syn_s, syn_e, s_clean, is_sign, is_sdh))

    audit_anchors = _match_synced_cues_to_ref(
        synced_cues=synced_cues,
        sub_emb=sub_emb,
        sub_emb_indices=keep_indices,
        ref_units=ref_units,
        ref_emb=ref_emb,
        search_radius_s=12.0,
    )

    eff_dur = max(duration_s, synced_cues[-1][1] if synced_cues else 0.0)
    (
        max_window_abs_err_s,
        worst_window_time_s,
        worst_window_signed_err_s,
        p90_abs_err_s,
        bad_windows,
    ) = _evaluate_audit_windows(audit_anchors, eff_dur)

    # 3. Detect staircase / uncompensated within-act linear drift pathology
    staircase_pathology = False
    kept_b = cue_b[keep_indices] if len(keep_indices) >= 2 else np.zeros(0, dtype=np.float64)
    b_diffs = np.abs(np.diff(kept_b)) if kept_b.size >= 2 else np.zeros(0, dtype=np.float64)
    is_piecewise_const = bool(b_diffs.size >= 2 and float(np.median(b_diffs)) < 1e-4)
    if (
        is_piecewise_const
        and k_breaks >= 10
        and abs(speed_a - 1.0) < 1e-4
        and (float(np.max(kept_b)) - float(np.min(kept_b))) >= 8.0
    ):
        staircase_pathology = True

    if not staircase_pathology and len(audit_anchors) >= 12:
        anc_pos = [a[0] for a in audit_anchors]
        anc_t = np.asarray([a[2] for a in audit_anchors], dtype=np.float64)
        anc_e = np.asarray([a[4] for a in audit_anchors], dtype=np.float64)
        run_start = 0
        for idx_p in range(1, len(audit_anchors) + 1):
            at_end = idx_p == len(audit_anchors)
            same_b = (
                not at_end
                and not _is_act_step_jump(
                    sub_cues,
                    cue_b,
                    keep_indices[anc_pos[idx_p - 1]],
                    keep_indices[anc_pos[idx_p]],
                )
            )
            if not same_b:
                if (idx_p - run_start) >= 12 and (anc_t[idx_p - 1] - anc_t[run_start]) >= 180.0:
                    slopes: List[float] = []
                    for p_i in range(run_start, idx_p - 1):
                        for p_j in range(p_i + 1, min(idx_p, p_i + 28)):
                            dt = anc_t[p_j] - anc_t[p_i]
                            if dt >= 30.0:
                                slopes.append((anc_e[p_j] - anc_e[p_i]) / dt)
                    if len(slopes) >= 8:
                        med_sl = float(np.median(slopes))
                        act_span = float(anc_t[idx_p - 1] - anc_t[run_start])
                        if abs(med_sl * act_span) > 0.85:
                            staircase_pathology = True
                            break
                run_start = idx_p

    # 4. Detect ghost cues stranded in pure silence at start/end edges
    ghost_cue_indices: List[int] = []
    if audit_anchors and vad_100hz.size > 100:
        first_anc_s = audit_anchors[0][2]
        last_anc_s = audit_anchors[-1][2]
        n_v = vad_100hz.size
        for pos, orig_i in enumerate(keep_indices):
            syn_s, syn_e, s_clean, is_sign, is_sdh = synced_cues[pos]
            if is_sign or is_sdh or not s_clean:
                continue
            is_early_orphan = (syn_s < first_anc_s - 2.0) and (syn_s < 60.0)
            is_late_orphan = (eff_dur > 60.0) and (syn_s > last_anc_s + 5.0) and (syn_s > eff_dur - 45.0)
            if is_early_orphan or is_late_orphan:
                v0 = max(0, int(round(max(0.0, syn_s - 0.15) * FRAME_HZ)))
                v1 = min(n_v, int(round((syn_e + 0.15) * FRAME_HZ)))
                if v1 > v0 and float(np.mean(vad_100hz[v0:v1])) < 0.08:
                    ghost_cue_indices.append(orig_i)

    # 5. Detect large uncovered dialogue gaps (e.g. truncated end / missing scene / unmerged double episode)
    uncovered_speech_s = 0.0
    uncovered_at_s = 0.0
    if check_uncovered and ref_units and synced_cues:
        ev_s = np.asarray([c[0] for c in synced_cues], dtype=np.float64)
        ev_e = np.asarray([c[1] for c in synced_cues], dtype=np.float64)
        run_cnt = 0
        run_t0 = 0.0
        run_t1 = 0.0
        for r_s, r_e, r_txt in ref_units:
            if len(r_txt) < 8 or (eff_dur > 90.0 and r_s > eff_dur - 60.0):
                continue
            is_cov = bool(np.any((ev_e >= r_s - 3.0) & (ev_s <= r_e + 3.0)))
            if not is_cov:
                if run_cnt == 0:
                    run_t0 = r_s
                run_t1 = r_e
                run_cnt += 1
            else:
                if run_cnt >= 8 and (run_t1 - run_t0) > uncovered_speech_s:
                    uncovered_speech_s = run_t1 - run_t0
                    uncovered_at_s = run_t0
                run_cnt = 0
        if run_cnt >= 8 and (run_t1 - run_t0) > uncovered_speech_s:
            uncovered_speech_s = run_t1 - run_t0
            uncovered_at_s = run_t0
        if uncovered_speech_s < 45.0:
            uncovered_speech_s = 0.0
            uncovered_at_s = 0.0

    # Detect bulldozed cue pileups (>= 4 consecutive non-zero-raw-gap cues clamped to 120ms steps)
    pileup_run = 0
    for k_p in range(1, len(keep_indices)):
        raw_dt = sub_cues[keep_indices[k_p]][0] - sub_cues[keep_indices[k_p - 1]][0]
        syn_dt = synced_cues[k_p][0] - synced_cues[k_p - 1][0]
        syn_dur = synced_cues[k_p][1] - synced_cues[k_p][0]
        if raw_dt > 0.20 and syn_dt <= 0.135 and syn_dur <= 0.36:
            pileup_run += 1
            if pileup_run >= 4 and uncovered_speech_s < 60.0:
                uncovered_speech_s = 60.0
                uncovered_at_s = synced_cues[k_p][0]
        else:
            pileup_run = 0

    is_warn = (
        (len(keep_indices) >= 25 and len(audit_anchors) < 5)
        or max_window_abs_err_s > 0.45
        or staircase_pathology
        or len(ghost_cue_indices) >= 2
        or uncovered_speech_s >= 45.0
    )

    return SyncAuditReport(
        status="WARN" if is_warn else "OK",
        anchors_checked=len(audit_anchors),
        max_window_abs_err_s=max_window_abs_err_s,
        worst_window_time_s=worst_window_time_s,
        worst_window_signed_err_s=worst_window_signed_err_s,
        p90_abs_err_s=p90_abs_err_s,
        bad_windows=bad_windows,
        staircase_pathology=staircase_pathology,
        ghost_cue_indices=ghost_cue_indices,
        uncovered_speech_s=uncovered_speech_s,
        uncovered_at_s=uncovered_at_s,
        audit_anchors=audit_anchors,
    )


def _render_synced_events(
    valid_events: Sequence[Any],
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    best_a: float,
    best_cue_b: np.ndarray,
    best_anchors: Sequence[SemanticAnchor],
    bundle: ReferenceBundle,
    extra_drop_indices: Optional[set] = None,
) -> Tuple[List[Any], List[int], int]:
    """Run Stages 4–6: orphan recap pruning, confidence-gated micro-snap, and monotonicity enforcement."""
    keep_indices: List[int] = []
    first_act_b = float(best_cue_b[0])
    has_recap_header = any(
        sub_cues[i][0] < 35.0 and _RECAP_RE.search(getattr(valid_events[i], "text", "") or "")
        for i in range(min(10, len(sub_cues)))
    )
    cut_recap_mode = has_recap_header or (first_act_b < -4.0)
    recap_end_raw_s = 0.0
    if cut_recap_mode and sub_cues:
        recap_end_raw_s = sub_cues[0][1]
        for r_i in range(1, len(sub_cues)):
            if sub_cues[r_i][0] > 95.0 or (sub_cues[r_i][0] - sub_cues[r_i - 1][1]) >= 8.0:
                break
            recap_end_raw_s = sub_cues[r_i][1]
    first_anc_cue = int(best_anchors[0].cue_idx)
    first_anc_vid_s = float(best_anchors[0].target_start)
    n_vad = bundle.vad_100hz.size
    dropped = extra_drop_indices or set()

    for i, (s_s, s_e, _, _, _) in enumerate(sub_cues):
        if i in dropped:
            continue
        proj_s = best_a * s_s + best_cue_b[i]
        proj_e = best_a * s_e + best_cue_b[i]
        if proj_e < 0.25 or (cut_recap_mode and proj_s < -0.12):
            continue
        if cut_recap_mode and i < first_anc_cue and proj_s < first_anc_vid_s - 0.40 and (s_s <= recap_end_raw_s + 2.0 or proj_s < 8.0):
            v0 = max(0, int(round(max(0.0, proj_s) * FRAME_HZ)))
            v1 = min(n_vad, int(round(max(proj_s + 0.3, proj_e) * FRAME_HZ)))
            vad_mean = float(np.mean(bundle.vad_100hz[v0:v1])) if v1 > v0 else 0.0
            if vad_mean < 0.22:
                continue
        if bundle.duration_s > 30.0 and proj_s > bundle.duration_s + 2.0:
            continue
        keep_indices.append(i)

    if len(keep_indices) < 5:
        return [], [], 0

    anchor_by_cue = {anc.cue_idx: anc for anc in best_anchors}
    emb_sign_intervals = [
        (ec.start, ec.end, ec.clean_text)
        for ec in bundle.embedded_cues
        if ec.is_sign and bundle.embedded_valid
    ]

    out_events: List[Any] = []
    refined_count = 0
    eff_fps = bundle.fps

    for pos_in_keep, i in enumerate(keep_indices):
        ev = valid_events[i].copy() if hasattr(valid_events[i], "copy") else copy.deepcopy(valid_events[i])
        s_raw, e_raw, s_clean, is_sign, is_sdh = sub_cues[i]
        dur_raw = max(0.35, (e_raw - s_raw) * best_a)
        base_s = max(0.0, best_a * s_raw + float(best_cue_b[i]))
        base_e = base_s + dur_raw

        new_s = base_s
        new_e = base_e

        if is_sign:
            for es_s, es_e, _ in emb_sign_intervals:
                if abs(es_s - base_s) <= 2.2:
                    new_s = es_s
                    new_e = es_e
                    break
            else:
                new_s = _snap_to_shot_cut(new_s, bundle.shot_cuts_s, eff_fps)
                new_e = new_s + dur_raw
        elif not is_sdh and i in anchor_by_cue:
            anc = anchor_by_cue[i]
            anc_dur = max(0.35, anc.target_end - anc.target_start)
            len_ratio = len(s_clean) / float(max(1, len(anc.ref_text)))
            prev_raw_gap = (s_raw - sub_cues[i - 1][1]) if i > 0 else 10.0
            delta_anc = anc.target_start - base_s
            is_one_to_one = (
                prev_raw_gap >= 0.25
                and anc.weight >= 0.32
                and 0.55 <= len_ratio <= 1.65
                and abs(dur_raw - anc_dur) <= 0.75
            )
            is_isolated_blunder_candidate = (
                0.65 < abs(delta_anc) <= 5.50
                and prev_raw_gap >= 0.20
                and anc.weight >= 0.30
                and 0.48 <= len_ratio <= 1.85
                and abs(dur_raw - anc_dur) <= 1.50
            )
            if (is_one_to_one and 0.025 <= abs(delta_anc) <= 0.65) or is_isolated_blunder_candidate:
                n_v = bundle.vad_100hz.size
                k_base = min(max(0, int(round((base_s + EDITORIAL_PREROLL_S) * FRAME_HZ))), max(0, n_v - 1))
                k_targ = min(max(0, int(round((anc.target_start + EDITORIAL_PREROLL_S) * FRAME_HZ))), max(0, n_v - 1))
                vad_at_base = float(np.mean(bundle.vad_100hz[max(0, k_base - 2) : min(n_v, k_base + 4)])) if n_v > 8 else 0.5
                vad_at_targ = float(np.mean(bundle.vad_100hz[k_targ : min(n_v, k_targ + 8)])) if n_v > 8 else 0.5
                vad_pre_targ = float(np.mean(bundle.vad_100hz[max(0, k_targ - 8) : max(1, k_targ - 1)])) if k_targ > 2 else 0.0
                if abs(delta_anc) <= 0.65:
                    high_conf_ok = anc.weight >= 0.42 and vad_at_targ >= 0.42 and vad_pre_targ < 0.34
                    early_ok = (delta_anc > 0.0) and (vad_at_base < 0.32 and vad_at_targ >= 0.44 and vad_pre_targ < 0.30)
                    late_ok = (delta_anc < 0.0) and (vad_at_targ >= 0.46 and vad_pre_targ < 0.28)
                    allow_snap = high_conf_ok or early_ok or late_ok
                else:
                    prev_lim = (out_events[-1].end / 1000.0 + 0.08) if out_events else 0.0
                    if pos_in_keep + 1 < len(keep_indices):
                        nxt_k = keep_indices[pos_in_keep + 1]
                        nxt_base = best_a * sub_cues[nxt_k][0] + float(best_cue_b[nxt_k])
                        if nxt_k in anchor_by_cue and anchor_by_cue[nxt_k].weight >= 0.30:
                            nxt_base = anchor_by_cue[nxt_k].target_start
                    else:
                        nxt_base = bundle.duration_s + 10.0
                    mono_ok = (anc.target_start >= prev_lim) and (anc.target_start + min(dur_raw, 0.55) <= nxt_base)
                    allow_snap = (
                        mono_ok
                        and anc.weight >= 0.30
                        and vad_at_base < 0.28
                        and vad_at_targ >= 0.44
                        and vad_pre_targ < 0.35
                    )
                if allow_snap:
                    cand_s = _snap_to_shot_cut(anc.target_start, bundle.shot_cuts_s, eff_fps)
                    if abs(cand_s - new_s) >= 0.020:
                        refined_count += 1
                    new_s = cand_s
                    new_e = new_s + dur_raw

        ev.start = max(0, int(round(new_s * 1000.0)))
        ev.end = max(ev.start + 350, int(round(new_e * 1000.0)))
        out_events.append(ev)

    # 6. Enforce strict monotonicity & clean >= 80ms (~2 frames) inter-subtitle visual gap
    min_gap_ms = 80
    for k in range(len(out_events) - 1):
        cur_ev = out_events[k]
        nxt_ev = out_events[k + 1]
        if nxt_ev.start < cur_ev.start + 120:
            nxt_ev.start = cur_ev.start + 120
            if nxt_ev.end < nxt_ev.start + 350:
                nxt_ev.end = nxt_ev.start + 350
        if cur_ev.end > nxt_ev.start - min_gap_ms:
            cur_ev.end = max(cur_ev.start + 300, nxt_ev.start - min_gap_ms)

    return out_events, keep_indices, refined_count


def _format_audit_note(status: str, audit_rep: SyncAuditReport, healed_actions: Sequence[str]) -> str:
    if status == "HEALED":
        acts_s = ", ".join(healed_actions)
        return f"Auto-corrigé ({acts_s}, max {audit_rep.max_window_abs_err_s:.2f}s)"
    if status == "OK":
        return f"OK (max {audit_rep.max_window_abs_err_s:.2f}s)"
    if audit_rep.staircase_pathology:
        return "WARN dérive escalier HDTV"
    if audit_rep.uncovered_speech_s >= 45.0:
        mm = int(audit_rep.uncovered_at_s // 60)
        ss = int(audit_rep.uncovered_at_s % 60)
        return f"WARN trou {int(audit_rep.uncovered_speech_s)}s vers {mm:02d}:{ss:02d}"
    if len(audit_rep.audit_anchors) < 5:
        return "WARN désynchronisation majeure"
    mm = int(audit_rep.worst_window_time_s // 60)
    ss = int(audit_rep.worst_window_time_s % 60)
    return f"WARN {mm:02d}:{ss:02d} ({audit_rep.worst_window_signed_err_s:+.2f}s)"


def _heal_sync_if_needed(
    valid_events: Sequence[Any],
    sub_cues: Sequence[Tuple[float, float, str, bool, bool]],
    sub_emb: np.ndarray,
    ref_units: Sequence[Tuple[float, float, str]],
    ref_emb: np.ndarray,
    bundle: ReferenceBundle,
    best_a: float,
    best_anchors: List[SemanticAnchor],
    best_cue_b: np.ndarray,
    best_k_breaks: int,
    out_events: List[Any],
    keep_indices: List[int],
    refined_count: int,
    allow_drift: bool,
    max_offset_s: float,
) -> Tuple[
    float,
    List[SemanticAnchor],
    np.ndarray,
    int,
    List[Any],
    List[int],
    int,
    SyncAuditReport,
    List[str],
]:
    """Run post-sync audit and multi-stage self-healing (speed recovery, local scene shift, ghost purge)."""
    audit_cur = audit_post_sync(
        out_events=out_events,
        keep_indices=keep_indices,
        sub_cues=sub_cues,
        sub_emb=sub_emb,
        ref_units=ref_units,
        ref_emb=ref_emb,
        vad_100hz=bundle.vad_100hz,
        speed_a=best_a,
        cue_b=best_cue_b,
        k_breaks=best_k_breaks,
        duration_s=bundle.duration_s,
    )
    if audit_cur.status == "OK":
        return best_a, best_anchors, best_cue_b, best_k_breaks, out_events, keep_indices, refined_count, audit_cur, []

    healed_actions: List[str] = []
    dropped_set: set = set()

    # Stage A: Per-Act Affine Slope Recovery (or global anchor slope fallback) on staircase / broadcast speedup drift
    if allow_drift and (
        audit_cur.staircase_pathology
        or best_k_breaks >= 8
        or audit_cur.max_window_abs_err_s > 0.42
    ):
        cand_b_aff, cand_k_aff, (_sp_aff, used_aff) = _solve_l0_potts_offsets(
            a=best_a,
            sub_cues=sub_cues,
            anchors=best_anchors,
            chapters_s=bundle.chapters_s,
            black_cuts_s=bundle.black_cuts_s,
            allow_act_affine=True,
            return_meta=True,
        )
        if used_aff:
            c_evs, c_keep, c_ref = _render_synced_events(
                valid_events, sub_cues, best_a, cand_b_aff, best_anchors, bundle, extra_drop_indices=dropped_set
            )
            if len(c_keep) >= 5:
                audit_cand = audit_post_sync(
                    c_evs, c_keep, sub_cues, sub_emb, ref_units, ref_emb,
                    bundle.vad_100hz, best_a, cand_b_aff, cand_k_aff, bundle.duration_s,
                )
                eliminates_stair = not audit_cand.staircase_pathology
                no_new_hole = audit_cand.uncovered_speech_s <= max(30.0, audit_cur.uncovered_speech_s + 10.0)
                improves_err = audit_cand.max_window_abs_err_s <= audit_cur.max_window_abs_err_s - 0.12
                collapses_k = cand_k_aff <= max(7, int(0.55 * max(1, best_k_breaks))) and audit_cand.max_window_abs_err_s <= audit_cur.max_window_abs_err_s + 0.05
                if eliminates_stair and no_new_hole and (improves_err or collapses_k or (audit_cur.staircase_pathology and audit_cand.status == "OK")):
                    best_cue_b = cand_b_aff
                    best_k_breaks = cand_k_aff
                    out_events = c_evs
                    keep_indices = c_keep
                    refined_count = c_ref
                    audit_cur = audit_cand
                    healed_actions.append("vitesse affine/acte")

    if allow_drift and (
        audit_cur.staircase_pathology
        or (abs(best_a - 1.0) < 1e-4 and (best_k_breaks >= 8 or audit_cur.max_window_abs_err_s > 0.45))
    ):
        slopes: List[float] = []
        for p_i in range(len(best_anchors)):
            ap = best_anchors[p_i]
            dp = ap.target_start - ap.sub_start
            for p_j in range(p_i + 1, min(len(best_anchors), p_i + 45)):
                aq = best_anchors[p_j]
                dx = aq.sub_start - ap.sub_start
                if dx < 45.0:
                    continue
                if dx > 360.0:
                    break
                dq = aq.target_start - aq.sub_start
                if abs(dq - dp) <= 14.0:
                    sl = (aq.target_start - ap.target_start) / dx
                    if 0.950 <= sl <= 1.055:
                        slopes.append(sl)
        if len(slopes) >= 20:
            sl_arr = np.asarray(slopes, dtype=np.float64)
            bin_sl = 0.001
            n_bins = int(round((1.055 - 0.950) / bin_sl)) + 1
            bins = np.clip(((sl_arr - 0.950) / bin_sl).astype(np.int32), 0, n_bins - 1)
            hist_s = np.convolve(np.bincount(bins, minlength=n_bins), np.array([0.5, 1.0, 0.5]), mode="same")
            a_mode = 0.950 + (int(np.argmax(hist_s)) + 0.5) * bin_sl
            inliers = sl_arr[np.abs(sl_arr - a_mode) <= 0.004]
            a_healed = round(float(np.median(inliers)), 5) if inliers.size >= 20 else 1.0
            if inliers.size >= 20 and abs(a_healed - 1.0) >= 0.0035:
                diffs_a = np.asarray([anc.target_start - a_healed * anc.sub_start for anc in best_anchors], dtype=np.float64)
                bs_healed = [float(np.percentile(diffs_a, p)) for p in (5, 20, 35, 50, 65, 80, 95)]
                cand_ancs = _collect_anchors_for_scale(
                    a=a_healed,
                    coarse_bs=bs_healed,
                    sub_cues=sub_cues,
                    sub_emb=sub_emb,
                    ref_units=ref_units,
                    ref_emb=ref_emb,
                    search_radius_s=max(46.0, min(90.0, max_offset_s * 0.25)),
                )
                if len(cand_ancs) >= 5:
                    cand_b, cand_k = _solve_l0_potts_offsets(
                        a=a_healed,
                        sub_cues=sub_cues,
                        anchors=cand_ancs,
                        chapters_s=bundle.chapters_s,
                        black_cuts_s=bundle.black_cuts_s,
                        allow_act_affine=True,
                    )
                    c_evs, c_keep, c_ref = _render_synced_events(
                        valid_events, sub_cues, a_healed, cand_b, cand_ancs, bundle, extra_drop_indices=dropped_set
                    )
                    if len(c_keep) >= 5:
                        audit_cand = audit_post_sync(
                            c_evs, c_keep, sub_cues, sub_emb, ref_units, ref_emb,
                            bundle.vad_100hz, a_healed, cand_b, cand_k, bundle.duration_s,
                        )
                        no_new_hole_a2 = audit_cand.uncovered_speech_s <= max(30.0, audit_cur.uncovered_speech_s + 10.0)
                        if (not audit_cand.staircase_pathology) and no_new_hole_a2 and (
                            audit_cand.status == "OK"
                            or audit_cand.max_window_abs_err_s < audit_cur.max_window_abs_err_s - 0.08
                            or (
                                audit_cur.staircase_pathology
                                and audit_cand.max_window_abs_err_s <= audit_cur.max_window_abs_err_s + 0.05
                                and cand_k <= int(0.5 * best_k_breaks)
                            )
                        ):
                            best_a = a_healed
                            best_anchors = cand_ancs
                            best_cue_b = cand_b
                            best_k_breaks = cand_k
                            out_events = c_evs
                            keep_indices = c_keep
                            refined_count = c_ref
                            audit_cur = audit_cand
                            healed_actions.append(f"vitesse x{a_healed:.5f}")

    # Stage B: Physically Constrained Surgical Local Scene Re-Alignment (one verified zone per pass, up to 4 passes)
    healed_zones_total = 0
    for _pass in range(4):
        if not audit_cur.bad_windows:
            break
        sorted_bad = sorted(audit_cur.bad_windows, key=lambda w: w[0])
        zones: List[Tuple[float, float, int, float]] = []
        for w_s, w_e, med_e, _ in sorted_bad:
            sgn = 1 if med_e > 0 else -1
            if zones and w_s <= zones[-1][1] + 25.0 and sgn == zones[-1][2]:
                zones[-1] = (zones[-1][0], max(zones[-1][1], w_e), sgn, max(zones[-1][3], abs(med_e)))
            else:
                zones.append((w_s, w_e, sgn, abs(med_e)))
        zones.sort(key=lambda z: z[3], reverse=True)

        anchor_by_pos = {a[0]: a for a in audit_cur.audit_anchors}
        pass_accepted = False
        for z_lo, z_hi, z_sgn, _ in zones:
            z_ancs = [
                a for a in audit_cur.audit_anchors
                if (z_lo - 8.0) <= a[2] <= (z_hi + 8.0) and (a[4] * z_sgn) > 0.22
            ]
            min_z_ancs = 2 if (z_hi <= 115.0 or z_lo >= max(0.0, bundle.duration_s - 115.0)) else 3
            if len(z_ancs) < min_z_ancs:
                continue
            p_first = z_ancs[0][0]
            p_last = z_ancs[-1][0]

            prev_good_pos: Optional[int] = None
            for q in range(p_first - 1, -1, -1):
                if q in anchor_by_pos and abs(anchor_by_pos[q][4]) <= 0.25:
                    prev_good_pos = q
                    break

            next_good_pos: Optional[int] = None
            for q in range(p_last + 1, len(keep_indices)):
                if q in anchor_by_pos and abs(anchor_by_pos[q][4]) <= 0.25:
                    next_good_pos = q
                    break

            if prev_good_pos is None:
                split_orig_lo = 0
                left_gap = float("inf")
            else:
                best_gap = -1.0
                best_split_pos = p_first
                for p in range(prev_good_pos + 1, p_first + 1):
                    g = (out_events[p].start - out_events[p - 1].end) / 1000.0
                    if g > best_gap:
                        best_gap = g
                        best_split_pos = p
                split_orig_lo = keep_indices[best_split_pos]
                left_gap = max(0.0, best_gap)

            if next_good_pos is None:
                split_orig_hi = len(sub_cues)
                right_gap = float("inf")
            else:
                best_gap = -1.0
                best_split_pos = p_last + 1
                for p in range(p_last + 1, next_good_pos + 1):
                    g = (out_events[p].start - out_events[p - 1].end) / 1000.0
                    if g > best_gap:
                        best_gap = g
                        best_split_pos = p
                split_orig_hi = keep_indices[best_split_pos]
                right_gap = max(0.0, best_gap)

            if split_orig_hi <= split_orig_lo:
                continue

            # Invariant 1: Unbiased full-slice consensus (never cherry-pick only outlier anchors!)
            slice_ancs = [a for a in audit_cur.audit_anchors if split_orig_lo <= a[1] < split_orig_hi]
            if len(slice_ancs) < min_z_ancs:
                continue
            slice_errs = np.asarray([a[4] for a in slice_ancs], dtype=np.float64)
            slice_wts = np.asarray([a[5] for a in slice_ancs], dtype=np.float64)
            slice_w_sum = max(1e-9, float(np.sum(slice_wts)))
            slice_med = _weighted_median(slice_errs, slice_wts)
            if abs(slice_med) <= 0.42 or (slice_med * z_sgn) <= 0.0:
                continue
            same_dir_frac = float(np.sum(slice_wts[(slice_errs * z_sgn) > 0.25])) / slice_w_sum
            if same_dir_frac < 0.68:
                continue
            delta_b = -slice_med

            # Invariant 2: Strict physical boundary causality & inter-scene silence guard
            if prev_good_pos is not None and delta_b < 0.0 and (left_gap + delta_b) < -0.15:
                continue
            if next_good_pos is not None and delta_b > 0.0 and (right_gap - delta_b) < -0.15:
                continue
            if prev_good_pos is not None and next_good_pos is not None:
                if left_gap < 0.85 or right_gap < 0.85:
                    continue
                if abs(delta_b) > 2.5 and (left_gap < 1.8 or right_gap < 1.8):
                    continue

            before_med_abs = _weighted_median(np.abs(slice_errs), slice_wts)
            before_inlier_w = float(np.sum(slice_wts[np.abs(slice_errs) <= 0.40])) / slice_w_sum
            before_outliers = int(np.count_nonzero(np.abs(slice_errs) > 1.25))

            cand_b = best_cue_b.copy()
            cand_b[split_orig_lo:split_orig_hi] += delta_b
            c_evs, c_keep, c_ref = _render_synced_events(
                valid_events, sub_cues, best_a, cand_b, best_anchors, bundle, extra_drop_indices=dropped_set
            )
            if len(c_keep) < 5:
                continue
            cand_k = sum(1 for k in range(1, len(c_keep)) if _is_act_step_jump(sub_cues, cand_b, c_keep[k - 1], c_keep[k]))
            audit_cand = audit_post_sync(
                c_evs, c_keep, sub_cues, sub_emb, ref_units, ref_emb,
                bundle.vad_100hz, best_a, cand_b, cand_k, bundle.duration_s,
            )

            # Invariant 3: Post-shift per-slice verification (the shifted slice itself MUST genuinely improve!)
            after_ancs = [a for a in audit_cand.audit_anchors if split_orig_lo <= a[1] < split_orig_hi]
            if len(after_ancs) < min_z_ancs:
                continue
            after_errs = np.asarray([a[4] for a in after_ancs], dtype=np.float64)
            after_wts = np.asarray([a[5] for a in after_ancs], dtype=np.float64)
            after_w_sum = max(1e-9, float(np.sum(after_wts)))
            after_med_abs = _weighted_median(np.abs(after_errs), after_wts)
            after_inlier_w = float(np.sum(after_wts[np.abs(after_errs) <= 0.40])) / after_w_sum
            after_outliers = int(np.count_nonzero(np.abs(after_errs) > 1.25))

            slice_ok = (
                after_med_abs <= min(0.38, 0.60 * before_med_abs)
                and after_inlier_w >= max(0.68, before_inlier_w + 0.15)
                and after_outliers <= before_outliers
            )
            if not slice_ok:
                continue

            improves_max = audit_cand.max_window_abs_err_s < audit_cur.max_window_abs_err_s - 0.08
            reduces_bad = (
                len(audit_cand.bad_windows) < len(audit_cur.bad_windows)
                and audit_cand.max_window_abs_err_s <= audit_cur.max_window_abs_err_s + 0.02
            )
            no_new_hole_b = audit_cand.uncovered_speech_s <= max(30.0, audit_cur.uncovered_speech_s + 10.0)
            if no_new_hole_b and (audit_cand.status == "OK" or improves_max or reduces_bad) and (
                audit_cand.status == "OK" or audit_cand.p90_abs_err_s <= audit_cur.p90_abs_err_s + 0.12
            ):
                best_cue_b = cand_b
                best_k_breaks = cand_k
                out_events = c_evs
                keep_indices = c_keep
                refined_count = c_ref
                audit_cur = audit_cand
                healed_zones_total += 1
                pass_accepted = True
                break
        if not pass_accepted:
            break
    if healed_zones_total > 0:
        healed_actions.append(f"recalage local ({healed_zones_total} zone{'s' if healed_zones_total > 1 else ''})")

    # Stage C: Purge ghost cues stranded in silence at start/end edges
    if audit_cur.ghost_cue_indices and len(keep_indices) - len(audit_cur.ghost_cue_indices) >= 5:
        n_ghosts = len(audit_cur.ghost_cue_indices)
        dropped_set.update(audit_cur.ghost_cue_indices)
        c_evs, c_keep, c_ref = _render_synced_events(
            valid_events, sub_cues, best_a, best_cue_b, best_anchors, bundle, extra_drop_indices=dropped_set
        )
        if len(c_keep) >= 5:
            out_events = c_evs
            keep_indices = c_keep
            refined_count = c_ref
            audit_cur = audit_post_sync(
                out_events, keep_indices, sub_cues, sub_emb, ref_units, ref_emb,
                bundle.vad_100hz, best_a, best_cue_b, best_k_breaks, bundle.duration_s,
            )
            healed_actions.append(f"purge {n_ghosts} silence")

    return best_a, best_anchors, best_cue_b, best_k_breaks, out_events, keep_indices, refined_count, audit_cur, healed_actions


# ---------------------------------------------------------------------------
# Fast Standalone Episode Auditor (for --audit / --audit-fix)
# ---------------------------------------------------------------------------

def _load_srt_safe(path: str, lang: Optional[str] = None) -> Optional[pysubs2.SSAFile]:
    if not path or not os.path.isfile(path) or os.path.getsize(path) <= 16:
        return None
    try:
        enc = encdetect.detectEncoding(path, lang) or "utf-8"
    except Exception:
        enc = "utf-8"
    for try_enc in (enc, "utf-8", "cp1252", "latin-1"):
        try:
            return pysubs2.SSAFile.load(path, encoding=try_enc)
        except Exception:
            continue
    return None


def _decode_audio_slice_16k(
    ffmpeg_bin: str,
    video_path: str,
    audio_idx: Optional[int],
    channels: int,
    start_s: float,
    dur_s: float,
) -> np.ndarray:
    """Decode `[start_s, start_s + dur_s]` via fast `-ss` keyframe seek to 16 kHz float32 mono."""
    map_arg = f"0:{audio_idx}" if audio_idx is not None else "0:a:0"
    if channels >= 6:
        af = "pan=mono|c0=0.75*FC+0.15*FL+0.15*FR,highpass=f=70"
        ac_args: List[str] = []
    else:
        af = "highpass=f=70"
        ac_args = ["-ac", "1"]

    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-accurate_seek", "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{dur_s:.3f}",
        "-i", video_path, "-vn", "-map", map_arg, *ac_args,
        "-af", af, "-ar", str(SAMPLE_RATE_16K), "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    arr = np.frombuffer(proc.stdout, dtype=np.float32) if proc.returncode == 0 and proc.stdout else np.zeros(0, dtype=np.float32)
    if (arr.size < 1600 or float(np.max(np.abs(arr))) < 0.002) and channels >= 6:
        cmd_fb = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-accurate_seek", "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{dur_s:.3f}",
            "-i", video_path, "-vn", "-map", map_arg, "-ac", "1",
            "-af", "highpass=f=70", "-ar", str(SAMPLE_RATE_16K), "-f", "f32le", "pipe:1",
        ]
        proc_fb = subprocess.run(cmd_fb, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc_fb.returncode == 0 and proc_fb.stdout:
            arr = np.frombuffer(proc_fb.stdout, dtype=np.float32)
    return arr.copy() if arr.size > 0 else np.zeros(0, dtype=np.float32)


def audit_existing_synced_srt(
    video_path: Any,
    synced_srt_path: Any,
    raw_srt_path: Optional[Any] = None,
    ref_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """Fast multi-level post-sync audit for existing `.fr.srt` sidecars without full 42m decode.

    Level 0 (~0.01s): structural checks + raw-vs-synced HDTV staircase detection.
    Level 1 (~0.5s): full-episode embedded text subtitle audit (when MKV has text SRT/ASS).
    Level 2 (~3-5s): 8-window parallel `-ss` audio + batched GPU Whisper + CTC onset probe.
    """
    video_path = os.fspath(video_path)
    synced_srt_path = os.fspath(synced_srt_path)
    raw_srt_path = os.fspath(raw_srt_path) if raw_srt_path is not None else None

    synced_ssa = _load_srt_safe(synced_srt_path)
    if synced_ssa is None:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN fichier illisible"}

    events, sub_cues = _extract_cues_from_events(getattr(synced_ssa, "events", []))
    spoken_cues = [(i, s, e, cl) for i, (s, e, cl, is_sign, is_sdh) in enumerate(sub_cues) if not is_sign and not is_sdh and len(cl) >= 4]
    if len(spoken_cues) < 15:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN fichier quasi-vide"}

    probe = _probe_container_full(video_path)
    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    duration_s = float(fmt.get("duration") or 0.0)
    last_sub_end_s = max((e for _, _, e, _ in spoken_cues), default=0.0)
    if duration_s >= 600.0 and last_sub_end_s < 0.55 * duration_s:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN sous-titre tronqué"}

    # Check 0: Monotonic raw-vs-synced spoken match -> detect uncompensated broadcast staircase drift
    step_times: List[float] = []
    if raw_srt_path:
        raw_ssa = _load_srt_safe(raw_srt_path)
        if raw_ssa is not None:
            _, raw_cues = _extract_cues_from_events(getattr(raw_ssa, "events", []))
            raw_spoken = [(s, cl) for (s, _, cl, is_sign, is_sdh) in raw_cues if not is_sign and not is_sdh and len(cl) >= 10]
            syn_spoken = [(s, cl) for (_, s, _, cl) in spoken_cues if len(cl) >= 10]
            if len(raw_spoken) >= 25 and len(syn_spoken) >= 25:
                txt_counts = Counter(cl for _, cl in raw_spoken)
                matched_pairs: List[Tuple[float, float]] = []
                r_ptr = 0
                n_raw = len(raw_spoken)
                for syn_s, syn_cl in syn_spoken:
                    if txt_counts[syn_cl] > 3:
                        continue
                    hi_ptr = min(n_raw, r_ptr + 65)
                    for r_j in range(r_ptr, hi_ptr):
                        if raw_spoken[r_j][1] == syn_cl:
                            matched_pairs.append((raw_spoken[r_j][0], syn_s))
                            r_ptr = r_j + 1
                            break
                if len(matched_pairs) >= 25:
                    r_arr = np.asarray([p[0] for p in matched_pairs], dtype=np.float64)
                    s_arr = np.asarray([p[1] for p in matched_pairs], dtype=np.float64)
                    offs = s_arr - r_arr
                    diffs = np.abs(np.diff(offs))
                    raw_steps = np.diff(r_arr)
                    syn_steps = np.diff(s_arr)
                    pile_run = 0
                    for k_m in range(raw_steps.size):
                        if raw_steps[k_m] > 0.30 and syn_steps[k_m] <= 0.14:
                            pile_run += 1
                            if pile_run >= 4:
                                return {
                                    "status": "WARN",
                                    "max_window_err_s": 9.99,
                                    "staircase_pathology": False,
                                    "note": "WARN empilement sous-titres",
                                }
                        else:
                            pile_run = 0
                    step_times = [float(s_arr[k + 1]) for k in range(diffs.size) if diffs[k] > 0.80]
                    plateau_jumps = 0
                    last_jump_t = -1e9
                    for k_p in range(3, offs.size - 4):
                        if diffs[k_p] > 0.60 and (float(s_arr[k_p + 1]) - last_jump_t) >= 20.0:
                            left_m = float(np.median(offs[k_p - 3 : k_p + 1]))
                            right_m = float(np.median(offs[k_p + 1 : k_p + 5]))
                            if abs(right_m - left_m) > 0.60:
                                plateau_jumps += 1
                                last_jump_t = float(s_arr[k_p + 1])
                    if (
                        plateau_jumps >= 10
                        and float(np.max(offs) - np.min(offs)) >= 8.0
                        and float(np.median(diffs)) < 0.005
                    ):
                        return {
                            "status": "WARN",
                            "max_window_err_s": 1.20,
                            "staircase_pathology": True,
                            "note": "WARN dérive escalier HDTV",
                        }

    sub_emb = encode_multilingual_texts([c[2] if c[2] else "." for c in sub_cues])
    if sub_emb is None:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN MiniLM indisponible"}

    # Check 1: Fast full-episode check against embedded text subtitle track when present (no bitmap PGS)
    audio_st = _select_best_audio_stream(streams, ref_lang, None)
    audio_lang = str(((audio_st or {}).get("tags") or {}).get("language") or ref_lang or "eng").lower()
    emb_stream = _select_best_embedded_sub_stream(streams, audio_lang)
    mandatory_probe_t: Optional[float] = None
    if emb_stream is not None:
        try:
            emb_ssa = vad.extract_embedded_subtitles(video_path, stream_index=int(emb_stream["index"]))
            _, emb_cues_raw = _extract_cues_from_events(getattr(emb_ssa, "events", []))
            ref_units = [(s, e, cl) for (s, e, cl, is_sign, is_sdh) in emb_cues_raw if not is_sign and not is_sdh and len(cl) >= 2]
            if len(ref_units) >= 35:
                ref_emb = encode_multilingual_texts([u[2] for u in ref_units])
                if ref_emb is not None:
                    dummy_vad = np.full(max(100, int(round(max(duration_s, last_sub_end_s) * FRAME_HZ)) + 50), 0.5, dtype=np.float32)
                    zero_b = np.zeros(len(sub_cues), dtype=np.float64)
                    emb_rep = audit_post_sync(
                        out_events=events,
                        keep_indices=list(range(len(sub_cues))),
                        sub_cues=sub_cues,
                        sub_emb=sub_emb,
                        ref_units=ref_units,
                        ref_emb=ref_emb,
                        vad_100hz=dummy_vad,
                        speed_a=1.0,
                        cue_b=zero_b,
                        k_breaks=0,
                        duration_s=duration_s,
                        check_uncovered=True,
                    )
                    if emb_rep.status == "OK" and emb_rep.anchors_checked >= 40:
                        return {
                            "status": "OK",
                            "max_window_err_s": round(emb_rep.max_window_abs_err_s, 3),
                            "p90_err_s": round(emb_rep.p90_abs_err_s, 3),
                            "worst_time_s": round(emb_rep.worst_window_time_s, 2),
                            "worst_signed_err_s": round(emb_rep.worst_window_signed_err_s, 3),
                            "staircase_pathology": False,
                            "note": f"Vérifié OK (max {emb_rep.max_window_abs_err_s:.2f}s)",
                        }
                    if emb_rep.bad_windows:
                        mandatory_probe_t = emb_rep.worst_window_time_s
        except Exception as exc:
            logger.debug("Embedded text audit fallback to audio probe: %s", exc)

    # Check 2: 8-Window Parallel Keyframe-Seek Audio + Batched GPU Whisper + CTC Probe
    audio_idx = int(audio_st["index"]) if audio_st and "index" in audio_st else None
    audio_ch = int((audio_st or {}).get("channels") or 2)
    ffmpeg_bin = vad.find_binary("ffmpeg")
    first_s = spoken_cues[0][1]
    last_s = spoken_cues[-1][1]
    span_s = max(60.0, last_s - first_s)
    max_t = duration_s if duration_s > 60.0 else (last_sub_end_s + 20.0)

    def _snap_to_dense_window(target_s: float) -> float:
        lo_s = max(0.0, target_s - 50.0)
        hi_s = min(max(0.0, max_t - 42.0), target_s + 50.0)
        best_t = max(0.0, min(max(0.0, max_t - 42.0), target_s))
        best_cnt = -1
        t_cand = lo_s
        while t_cand <= hi_s + 0.1:
            cnt = sum(1 for _, s, _, _ in spoken_cues if t_cand <= s <= t_cand + 42.0)
            if cnt > best_cnt:
                best_cnt = cnt
                best_t = t_cand
            t_cand += 12.0
        return best_t

    raw_wins: List[Tuple[float, float]] = [(max(0.0, first_s - 2.0), min(max_t, first_s + 40.0))]
    for frac in (0.16, 0.32, 0.50, 0.68, 0.84):
        ws_f = _snap_to_dense_window(first_s + frac * span_s - 20.0)
        raw_wins.append((ws_f, min(max_t, ws_f + 42.0)))
    end_w = max(0.0, last_s - 38.0)
    raw_wins.append((end_w, min(max_t, end_w + 42.0)))

    extra_centers: List[float] = []
    if mandatory_probe_t is not None:
        extra_centers.append(mandatory_probe_t)
    if step_times:
        extra_centers.append(step_times[len(step_times) // 3])
        if len(step_times) >= 2:
            extra_centers.append(step_times[(2 * len(step_times)) // 3])
    for ec_t in extra_centers[:2]:
        ws_e = _snap_to_dense_window(ec_t - 20.0)
        raw_wins.append((ws_e, min(max_t, ws_e + 42.0)))

    # Merge overlapping probe slices
    raw_wins.sort(key=lambda x: x[0])
    merged_wins: List[Tuple[float, float]] = []
    for ws_t, we_t in raw_wins:
        if we_t <= ws_t + 6.0:
            continue
        if merged_wins and ws_t <= merged_wins[-1][1] + 1.5:
            merged_wins[-1] = (merged_wins[-1][0], max(merged_wins[-1][1], we_t))
        else:
            merged_wins.append((ws_t, we_t))

    with ThreadPoolExecutor(max_workers=4) as ex:
        pcm_slices = list(
            ex.map(
                lambda w: _decode_audio_slice_16k(ffmpeg_bin, video_path, audio_idx, audio_ch, w[0], w[1] - w[0]),
                merged_wins,
            )
        )

    pad_zeros = np.zeros(SAMPLE_RATE_16K, dtype=np.float32)
    concat_parts: List[np.ndarray] = []
    slice_map: List[Tuple[float, float, float, int]] = []  # (cat_s, cat_e, vid_s, win_idx)
    cur_samp = 0
    for w_idx, ((ws_t, _), arr) in enumerate(zip(merged_wins, pcm_slices)):
        if arr.size < SAMPLE_RATE_16K:
            continue
        c_s = cur_samp / float(SAMPLE_RATE_16K)
        cur_samp += arr.size
        c_e = cur_samp / float(SAMPLE_RATE_16K)
        slice_map.append((c_s, c_e, ws_t, w_idx))
        concat_parts.append(arr)
        concat_parts.append(pad_zeros)
        cur_samp += pad_zeros.size

    if not concat_parts:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN audio illisible"}

    concat_pcm = np.concatenate(concat_parts)
    first_slice_head_s = (
        slice_map[0][1]
        if (slice_map and merged_wins and merged_wins[0][0] < 95.0)
        else None
    )
    probe_segs = _transcribe_full_episode_gpu(
        concat_pcm,
        allow_cold_open_pass=first_slice_head_s is not None,
        cold_open_head_s=first_slice_head_s,
    )
    if len(probe_segs) < 5:
        return {"status": "OK", "max_window_err_s": 0.0, "staircase_pathology": False, "note": "Vérifié OK (audio sparse)"}

    # Refine English probe segment boundaries with batched Wav2Vec2-CTC (~0.2s) for ±20ms ground truth
    if audio_lang[:2] in ("", "en", "un"):
        ws_targets: List[int] = []
        ws_reqs: List[Tuple[float, float, str]] = []
        for idx_ws, ws in enumerate(probe_segs):
            if ws.lang in ("", "en", "eng") and len(ws.clean_text) >= 4:
                prev_e = probe_segs[idx_ws - 1].end if idx_ws > 0 else 0.0
                next_s = probe_segs[idx_ws + 1].start if idx_ws + 1 < len(probe_segs) else ws.end + 2.0
                w_lo = max(0.0, max(prev_e - 0.04, ws.start - 0.50))
                w_hi = min(next_s + 0.06, ws.end + 0.50)
                if w_hi <= w_lo + 0.25:
                    w_lo = max(0.0, ws.start - 0.35)
                    w_hi = ws.end + 0.35
                ws_targets.append(idx_ws)
                ws_reqs.append((w_lo, w_hi, ws.clean_text))
        if ws_reqs:
            ctc_outs = ctc_force_align_batch(audio_16k=concat_pcm, requests=ws_reqs)
            for idx_ws, ctc in zip(ws_targets, ctc_outs):
                if ctc is not None:
                    ws = probe_segs[idx_ws]
                    on_s, off_s, fw_conf, lw_conf = ctc
                    has_conf_w0 = bool(ws.words and ws.words[0].prob >= 0.60)
                    max_on_shift = 0.22 if (has_conf_w0 and fw_conf < 0.72) else 0.55
                    if fw_conf >= 0.45 and abs(on_s - ws.start) <= max_on_shift:
                        ws.start = on_s
                    if lw_conf >= 0.45 and off_s > ws.start + 0.15 and abs(off_s - ws.end) <= 0.65:
                        ws.end = off_s

    cat_starts = np.asarray([m[0] for m in slice_map], dtype=np.float64)
    probe_ref_units: List[Tuple[float, float, str]] = []
    probe_ref_win: List[int] = []
    for seg in probe_segs:
        m_idx = max(0, min(len(slice_map) - 1, int(np.searchsorted(cat_starts, seg.start, side="right")) - 1))
        c_lo, c_hi, vid_lo, w_idx = slice_map[m_idx]
        if seg.start > c_hi + 0.35:
            continue
        vid_s = max(0.0, vid_lo + max(0.0, seg.start - c_lo) - EDITORIAL_PREROLL_S)
        vid_e = max(vid_s + 0.35, vid_lo + min(c_hi - c_lo, max(0.0, seg.end - c_lo)) + 0.12)
        probe_ref_units.append((vid_s, vid_e, seg.clean_text))
        probe_ref_win.append(w_idx)

    if len(probe_ref_units) < 5:
        return {"status": "OK", "max_window_err_s": 0.0, "staircase_pathology": False, "note": "Vérifié OK (audio sparse)"}

    # Subset synced cues overlapping the probe windows ± 16s for lightning-fast MiniLM encoding
    sub_subset_indices = [
        i for i, (s, e, _, is_sign, is_sdh) in enumerate(sub_cues)
        if any((ws_t - 16.0) <= s <= (we_t + 16.0) for ws_t, we_t in merged_wins)
    ]
    if not sub_subset_indices:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN aucun sous-titre sur zones"}

    sub_subset_cues = [sub_cues[i] for i in sub_subset_indices]
    sub_sub_emb = sub_emb[sub_subset_indices]
    ref_emb = encode_multilingual_texts([u[2] for u in probe_ref_units])
    if ref_emb is None:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN MiniLM indisponible"}

    anchors = _match_synced_cues_to_ref(
        synced_cues=sub_subset_cues,
        sub_emb=sub_sub_emb,
        sub_emb_indices=list(range(len(sub_subset_cues))),
        ref_units=probe_ref_units,
        ref_emb=ref_emb,
        search_radius_s=12.0,
    )

    # Evaluate each merged probe window
    win_results: List[Tuple[float, float, float, int]] = []
    worst_unmatched_t: Optional[float] = None
    for ws_t, we_t in merged_wins:
        w_ancs = [a for a in anchors if (ws_t - 2.0) <= a[2] <= (we_t + 2.0)]
        n_spoken_in_w = sum(1 for s, _e, _, is_sign, is_sdh in sub_subset_cues if not is_sign and not is_sdh and ws_t <= s <= we_t)
        n_ref_in_w = sum(1 for r_s, _, _ in probe_ref_units if ws_t <= r_s <= we_t)
        is_sparse_head = ws_t < 95.0 and n_spoken_in_w <= 5
        min_w_ancs = 2 if is_sparse_head else 4
        min_w_sum = 0.40 if is_sparse_head else 0.80
        if len(w_ancs) >= min_w_ancs and sum(a[5] for a in w_ancs) >= min_w_sum:
            med_e = _coherent_window_error(
                np.asarray([a[4] for a in w_ancs], dtype=np.float64),
                np.asarray([a[5] for a in w_ancs], dtype=np.float64),
            )
            win_results.append((ws_t, we_t, med_e, len(w_ancs)))
        elif n_spoken_in_w >= 6 and n_ref_in_w >= 6 and len(w_ancs) == 0:
            worst_unmatched_t = 0.5 * (ws_t + we_t)

    total_spoken_probed = sum(1 for s, _e, _, is_sign, is_sdh in sub_subset_cues if not is_sign and not is_sdh and any(wt <= s <= wet for wt, wet in merged_wins))
    if len(anchors) < 6 and total_spoken_probed >= 25:
        return {"status": "WARN", "max_window_err_s": 9.99, "staircase_pathology": False, "note": "WARN désynchronisation majeure (>12s)"}

    if worst_unmatched_t is not None:
        mm = int(worst_unmatched_t // 60)
        ss = int(worst_unmatched_t % 60)
        return {
            "status": "WARN",
            "max_window_err_s": 12.0,
            "worst_time_s": round(worst_unmatched_t, 2),
            "worst_signed_err_s": 0.0,
            "staircase_pathology": False,
            "note": f"WARN {mm:02d}:{ss:02d} (désynchro >12s)",
        }

    if not win_results:
        return {"status": "OK", "max_window_err_s": 0.0, "staircase_pathology": False, "note": "Vérifié OK"}

    worst_w = max(win_results, key=lambda w: abs(w[2]))
    max_abs = abs(worst_w[2])
    worst_t = 0.5 * (worst_w[0] + worst_w[1])
    worst_signed = worst_w[2]
    all_errs = np.asarray([abs(a[4]) for a in anchors], dtype=np.float64)
    p90_e = float(np.percentile(all_errs, 90)) if all_errs.size > 0 else max_abs

    if max_abs > 0.45:
        mm = int(worst_t // 60)
        ss = int(worst_t % 60)
        return {
            "status": "WARN",
            "max_window_err_s": round(max_abs, 3),
            "p90_err_s": round(p90_e, 3),
            "worst_time_s": round(worst_t, 2),
            "worst_signed_err_s": round(worst_signed, 3),
            "staircase_pathology": False,
            "note": f"WARN {mm:02d}:{ss:02d} ({worst_signed:+.2f}s)",
        }

    return {
        "status": "OK",
        "max_window_err_s": round(max_abs, 3),
        "p90_err_s": round(p90_e, 3),
        "worst_time_s": round(worst_t, 2),
        "worst_signed_err_s": round(worst_signed, 3),
        "staircase_pathology": False,
        "note": f"Vérifié OK (max {max_abs:.2f}s)",
    }


# ---------------------------------------------------------------------------
# Main End-to-End Pixel-Perfect Synchronization Entry Point
# ---------------------------------------------------------------------------

def synchronize_pixel_perfect(
    subs: Any,
    ref_path: Any,
    sub_lang: Optional[str] = None,
    ref_lang: Optional[str] = None,
    ref_stream: Optional[int] = None,
    max_offset_s: float = 600.0,
    allow_drift: bool = True,
    fps: Optional[float] = None,
    export_clean_ref_path: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Run the full Pixel-Perfect synchronization pipeline on `subs` (`Subtitles` object).

    Returns a dictionary compatible with `SyncResult` construction, or `None` if `ref_path`
    is synthetic non-speech test tones or a standalone subtitle file (delegating cleanly to
    the deterministic envelope aligner).
    """
    ref_path = os.fspath(ref_path)
    if export_clean_ref_path is not None:
        export_clean_ref_path = os.fspath(export_clean_ref_path)
    if not os.path.exists(ref_path) or vad.is_subtitle_file_path(ref_path) or str(ref_path).lower().endswith(".pcm"):
        return None

    events = [ev for ev in getattr(subs, "events", []) if not getattr(ev, "is_comment", False)]
    if len(events) < 5:
        return None

    bundle = extract_pixel_reference_bundle(
        ref_path=ref_path,
        ref_lang=ref_lang,
        ref_stream=ref_stream,
        fps=fps,
    )

    if export_clean_ref_path and not bundle.is_synthetic_audio:
        try:
            export_clean_reference_srt(bundle, export_clean_ref_path)
        except Exception as exc:
            logger.warning("Failed to export clean reference SRT: %s", exc)

    # Synthetic sine-wave test fixtures (`tests/fixtures_gen.py`) have 0 real words -> use deterministic aligner!
    has_valid_whisper = bool(bundle.whisper_segments) and (bundle.whisper_emb is not None)
    has_valid_emb = bool(bundle.embedded_valid and bundle.embedded_cues and bundle.embedded_emb is not None)
    if bundle.is_synthetic_audio or (not has_valid_whisper and not has_valid_emb):
        return None

    # 1. Prepare target subtitle cues (dropping translator/site watermark noise & classifying signs/recaps)
    valid_events, sub_cues = _extract_cues_from_events(events)

    if len(sub_cues) < 5:
        return None

    sub_emb = encode_multilingual_texts([c[2] if c[2] else "." for c in sub_cues])
    if sub_emb is None:
        return None

    # 2. Build Audio-Verified Reference Units:
    #    - If MKV has an audited & CTC-recalibrated embedded track, combine it with Whisper segments
    #      (especially for foreign-language scenes like Spanish in Breaking Bad that English subs skip!).
    #    - Otherwise use GPU Whisper segments directly (with editorial preroll applied).
    ref_units: List[Tuple[float, float, str]] = []
    ref_vecs_list: List[np.ndarray] = []

    if bundle.embedded_valid and bundle.embedded_cues and bundle.embedded_emb is not None:
        for idx_e, ec in enumerate(bundle.embedded_cues):
            if ec.is_sdh or ec.is_sign or len(ec.clean_text) < 2:
                continue
            rs = ec.refined_start if ec.refined_start is not None else ec.start
            re_t = ec.refined_end if ec.refined_end is not None else ec.end
            ref_units.append((rs, re_t, ec.clean_text))
            ref_vecs_list.append(bundle.embedded_emb[idx_e])

    # Always include Whisper GPU utterances that aren't already covered (covers Elementary S01 AND Spanish Cartel scenes!)
    if bundle.whisper_segments and bundle.whisper_emb is not None:
        existing_starts = np.asarray([u[0] for u in ref_units], dtype=np.float64) if ref_units else np.zeros(0)
        for idx_w, ws in enumerate(bundle.whisper_segments):
            if len(ws.clean_text) < 2:
                continue
            ws_preroll = max(0.0, ws.start - EDITORIAL_PREROLL_S)
            ws_end = max(ws_preroll + 0.4, ws.end + 0.12)
            if existing_starts.size > 0 and np.min(np.abs(existing_starts - ws_preroll)) <= 0.65:
                continue
            ref_units.append((ws_preroll, ws_end, ws.clean_text))
            ref_vecs_list.append(bundle.whisper_emb[idx_w])

    if len(ref_units) < 5:
        return None

    order_r = np.argsort([u[0] for u in ref_units])
    ref_units = [ref_units[k] for k in order_r]
    ref_emb = np.vstack([ref_vecs_list[k] for k in order_r])

    sub_starts = np.asarray([c[0] for c in sub_cues], dtype=np.float64)
    ref_starts = np.asarray([u[0] for u in ref_units], dtype=np.float64)

    # 3. Coarse Hough voting over speed ratios & multi-act offsets
    hyps = _hough_coarse_hypotheses(
        sub_starts=sub_starts,
        sub_emb=sub_emb,
        sub_texts=[c[2] for c in sub_cues],
        ref_starts=ref_starts,
        ref_emb=ref_emb,
        ref_texts=[u[2] for u in ref_units],
        max_offset_s=max_offset_s,
        allow_drift=allow_drift,
    )

    # Group coarse bs by speed factor `a`, always evaluating `a = 1.0` first to record baseline breaks
    by_a: Dict[float, List[float]] = {}
    for a_h, b_h in hyps:
        by_a.setdefault(a_h, []).append(b_h)

    best_a = 1.0
    best_anchors: List[SemanticAnchor] = []
    best_cue_b = np.zeros(len(sub_cues), dtype=np.float64)
    best_k_breaks = 0
    best_split_cues: List[int] = [0]
    best_used_affine = False
    best_obj = -1e18
    k_br_1: Optional[int] = None
    tight_w_1 = 0.0
    ancs_by_a: Dict[float, List[SemanticAnchor]] = {}

    for a_cand, bs_cand in sorted(by_a.items(), key=lambda kv: (0 if abs(kv[0] - 1.0) < 1e-6 else 1, kv[0])):
        ancs = _collect_anchors_for_scale(
            a=a_cand,
            coarse_bs=bs_cand,
            sub_cues=sub_cues,
            sub_emb=sub_emb,
            ref_units=ref_units,
            ref_emb=ref_emb,
            search_radius_s=46.0,
        )
        if len(ancs) < 5:
            continue
        ancs_by_a[a_cand] = ancs
        cue_b, k_br, (sp_cues, used_aff) = _solve_l0_potts_offsets(
            a=a_cand,
            sub_cues=sub_cues,
            anchors=ancs,
            chapters_s=bundle.chapters_s,
            black_cuts_s=bundle.black_cuts_s,
            allow_act_affine=False,
            return_meta=True,
        )
        # Score hypothesis by total tightly-aligned semantic weight minus drift/break regularization
        tight_w = sum(
            anc.weight
            for anc in ancs
            if abs((a_cand * anc.sub_start + cue_b[anc.cue_idx]) - anc.target_start) <= 0.40
        )
        total_w = sum(anc.weight for anc in ancs)
        if abs(a_cand - 1.0) < 1e-6:
            drift_pen = 0.0
            k_br_1 = k_br
            tight_w_1 = tight_w
        else:
            drift_pen = min(8.5, max(3.2, 0.03 * total_w))
            is_std_fps = any(abs(a_cand - r_std) < 1.5e-4 for r_std in _STD_FPS_RATIOS)
            # Only penalize custom speed factors (< 3.8%) when they fail to collapse staircase breaks!
            if not is_std_fps and abs(a_cand - 1.0) < 0.038 and k_br >= 2:
                collapses_staircase = (
                    k_br_1 is not None
                    and k_br_1 >= 8
                    and k_br <= min(8, max(2, int(0.60 * k_br_1)))
                    and tight_w >= tight_w_1 - 2.0
                )
                if not collapses_staircase:
                    drift_pen += 50.0
        obj = tight_w - drift_pen - 0.35 * k_br - 1.25 * max(0, k_br - 7)
        if obj > best_obj:
            best_obj = obj
            best_a = a_cand
            best_anchors = ancs
            best_cue_b = cue_b
            best_k_breaks = k_br
            best_split_cues = sp_cues
            best_used_affine = used_aff

    # Second pass: when piecewise-constant offsets leave staircase breaks (partial/variable NBC act speedup),
    # allow regularized per-act affine linear drift inside DP segments to eliminate staircases cleanly.
    if allow_drift and ancs_by_a and ((k_br_1 is not None and k_br_1 >= 8) or best_k_breaks >= 8):
        for a_cand, ancs in ancs_by_a.items():
            cue_b, k_br, (sp_cues, used_aff) = _solve_l0_potts_offsets(
                a=a_cand,
                sub_cues=sub_cues,
                anchors=ancs,
                chapters_s=bundle.chapters_s,
                black_cuts_s=bundle.black_cuts_s,
                allow_act_affine=True,
                return_meta=True,
            )
            if not used_aff:
                continue
            tight_w = sum(
                anc.weight
                for anc in ancs
                if abs((a_cand * anc.sub_start + cue_b[anc.cue_idx]) - anc.target_start) <= 0.40
            )
            total_w = sum(anc.weight for anc in ancs)
            if abs(a_cand - 1.0) < 1e-6:
                drift_pen = 2.5
            else:
                drift_pen = min(8.5, max(3.2, 0.03 * total_w)) + 2.5
                is_std_fps = any(abs(a_cand - r_std) < 1.5e-4 for r_std in _STD_FPS_RATIOS)
                if not is_std_fps and abs(a_cand - 1.0) < 0.038 and k_br >= 2:
                    collapses_staircase = (
                        k_br_1 is not None
                        and k_br_1 >= 8
                        and k_br <= 8
                        and tight_w >= tight_w_1 - 1.5
                    )
                    if not collapses_staircase:
                        drift_pen += 50.0
            obj = tight_w - drift_pen - 0.35 * k_br - 1.25 * max(0, k_br - 7)
            if obj > best_obj:
                best_obj = obj
                best_a = a_cand
                best_anchors = ancs
                best_cue_b = cue_b
                best_k_breaks = k_br
                best_split_cues = sp_cues
                best_used_affine = used_aff

    if len(best_anchors) < 5:
        return None

    # 4–6. Render initial synchronized events (recap prune, CTC micro-snap, monotonicity)
    out_events, keep_indices, refined_count = _render_synced_events(
        valid_events=valid_events,
        sub_cues=sub_cues,
        best_a=best_a,
        best_cue_b=best_cue_b,
        best_anchors=best_anchors,
        bundle=bundle,
    )
    if len(keep_indices) < 5:
        return None

    # 7. Post-Sync Audit & Multi-Stage Auto-Healing (Stage A: slope recovery, Stage B: local scene shift, Stage C: ghost purge)
    (
        best_a,
        best_anchors,
        best_cue_b,
        best_k_breaks,
        out_events,
        keep_indices,
        refined_count,
        audit_rep,
        healed_actions,
    ) = _heal_sync_if_needed(
        valid_events=valid_events,
        sub_cues=sub_cues,
        sub_emb=sub_emb,
        ref_units=ref_units,
        ref_emb=ref_emb,
        bundle=bundle,
        best_a=best_a,
        best_anchors=best_anchors,
        best_cue_b=best_cue_b,
        best_k_breaks=best_k_breaks,
        out_events=out_events,
        keep_indices=keep_indices,
        refined_count=refined_count,
        allow_drift=allow_drift,
        max_offset_s=max_offset_s,
    )

    if len(keep_indices) < 5:
        return None

    # Mutate `subs` deep-copy cleanly
    synced_subs = copy.deepcopy(subs)
    synced_subs.events = out_events

    median_b = float(np.median(best_cue_b[keep_indices]))
    max_change = float(
        max(
            abs((out_events[k].start / 1000.0) - sub_cues[keep_indices[k]][0])
            for k in range(len(keep_indices))
        )
    )

    # Build window_offsets summary for pipeline diagnostics & continuous-vs-HDTV candidate scoring
    win_offsets = _build_win_offsets_from_cue_b(
        keep_indices=keep_indices,
        sub_cues=sub_cues,
        cue_b=best_cue_b,
        split_cues=best_split_cues if not healed_actions else None,
    )

    formula = aligner.FormulaLine(
        a=best_a,
        b=median_b,
        piecewise_anchors=None,
    )

    act_affine_used = bool(best_used_affine or any("affine" in h for h in healed_actions))
    audit_status = "HEALED" if (healed_actions and audit_rep.status == "OK") else audit_rep.status
    audit_dict = {
        "status": audit_status,
        "healed": bool(healed_actions),
        "healed_actions": healed_actions,
        "act_affine": act_affine_used,
        "anchors_checked": audit_rep.anchors_checked,
        "max_window_err_s": round(audit_rep.max_window_abs_err_s, 3),
        "p90_err_s": round(audit_rep.p90_abs_err_s, 3),
        "worst_time_s": round(audit_rep.worst_window_time_s, 2),
        "worst_signed_err_s": round(audit_rep.worst_window_signed_err_s, 3),
        "staircase_pathology": audit_rep.staircase_pathology,
        "uncovered_speech_s": round(audit_rep.uncovered_speech_s, 1),
        "uncovered_at_s": round(audit_rep.uncovered_at_s, 1),
        "note": _format_audit_note(audit_status, audit_rep, healed_actions),
    }

    return {
        "synced_subs": synced_subs,
        "a": best_a,
        "b": median_b,
        "k_breaks": best_k_breaks,
        "act_affine": act_affine_used,
        "anchors_count": len(best_anchors),
        "refined_count": refined_count,
        "max_change": max_change,
        "window_offsets": win_offsets,
        "formula": formula,
        "vad_100hz": bundle.vad_100hz,
        "audit": audit_dict,
    }
