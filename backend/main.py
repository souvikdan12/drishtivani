import asyncio
import csv
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# Suppress harmless Windows symlink warnings from Hugging Face Hub
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import av
import ctranslate2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
LOG_FILE = OUTPUT_DIR / "benchmark_logs.csv"

LOADED_MODELS: dict[str, WhisperModel] = {}
MODEL_LOAD_LOCK = threading.Lock()
ASR_EXECUTION_LOCK = threading.Lock()
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}

DEFAULT_MODEL = "base"
SUPPORTED_MODELS = ("tiny", "base", "small", "medium")
ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".m4a"}
SAMPLE_RATE = 16000

CPU_CORES = os.cpu_count() or 8
WORKER_COUNT = max(2, min(4, CPU_CORES // 4)) if CPU_CORES >= 8 else 2
THREADS_PER_WORKER = max(2, CPU_CORES // WORKER_COUNT)

HINGLISH_MARKERS = {
    "hai", "hain", "mein", "aur", "kya", "hum", "aap", "yeh", "woh", "kaise",
    "kyunki", "toh", "bhi", "nahi", "nhi", "karna", "hota", "hoti", "hote",
    "samajh", "chaliye", "aaj", "dekhte", "isliye", "matlab", "agar", "lekin",
    "phir", "dosto", "namaste", "dekho", "suno", "padhte", "samjhenge",
    "seekhenge", "karenge", "karo", "raha", "rahe", "rahi", "iska", "uska",
    "bahut", "accha", "achha", "theek", "thik", "abhi", "yahan", "wahan",
    "jaise", "waise", "koi", "kuch", "sab", "liye", "saath", "baad", "pehle",
}

HINGLISH_WORD_NORM = {
    "isa": "is",
    "eka": "ek",
    "men": "mein",
    "haim": "hain",
    "yah": "yeh",
    "vah": "woh",
    "kyaa": "kya",
    "haam": "haan",
    "haan": "haan",
    "aura": "aur",
    "tathaa": "tatha",
    "apanaa": "apna",
    "ham": "hum",
    "hama": "hum",
    "aaja": "aaj",
    "samajha": "samajh",
    "bilkula": "bilkul",
    "bahuta": "bahut",
}

JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dv-job")


def find_ffmpeg_binary() -> Optional[str]:
    """Locate ffmpeg.exe even if VS Code terminal hasn't refreshed Windows PATH."""
    found = shutil.which("ffmpeg")
    if found:
        return found

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
    ]
    winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.exists():
        candidates.extend(winget_pkgs.glob("**/ffmpeg.exe"))

    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


FFMPEG_BIN = find_ffmpeg_binary()


def is_model_cached(model_size: str) -> bool:
    """Return True if the faster-whisper CTranslate2 model files exist locally."""
    cache_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--Systran--faster-whisper-{model_size}"
        / "snapshots"
    )
    if not cache_dir.exists():
        return False
    return any(snap.is_dir() and (snap / "model.bin").exists() for snap in cache_dir.iterdir())


def get_device_config() -> tuple[str, str]:
    """Select GPU float16 when CUDA is available, otherwise optimized CPU int8."""
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def get_whisper_model(model_size: str) -> tuple[WhisperModel, str]:
    """Load and cache a faster-whisper model, preferring offline local cache first."""
    requested = (model_size or DEFAULT_MODEL).strip().lower()
    if requested not in SUPPORTED_MODELS:
        requested = DEFAULT_MODEL

    with MODEL_LOAD_LOCK:
        if requested in LOADED_MODELS:
            return LOADED_MODELS[requested], requested

        device, compute_type = get_device_config()
        model_kwargs = {
            "device": device,
            "compute_type": compute_type,
            "cpu_threads": THREADS_PER_WORKER,
            "num_workers": WORKER_COUNT,
        }

        if is_model_cached(requested):
            LOADED_MODELS[requested] = WhisperModel(
                requested, local_files_only=True, **model_kwargs
            )
            return LOADED_MODELS[requested], requested

        # Attempt online download if not locally cached
        try:
            LOADED_MODELS[requested] = WhisperModel(
                requested, local_files_only=False, **model_kwargs
            )
            return LOADED_MODELS[requested], requested
        except Exception as exc:
            # Fallback to cached default model if requested model isn't available offline
            if requested != DEFAULT_MODEL and is_model_cached(DEFAULT_MODEL):
                if DEFAULT_MODEL not in LOADED_MODELS:
                    LOADED_MODELS[DEFAULT_MODEL] = WhisperModel(
                        DEFAULT_MODEL, local_files_only=True, **model_kwargs
                    )
                return LOADED_MODELS[DEFAULT_MODEL], DEFAULT_MODEL
            raise RuntimeError(
                f"Model '{requested}' is not cached locally and could not be downloaded: {exc}"
            ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        device, compute_type = get_device_config()
        print(
            f"[DrishtiVani] Preloading faster-whisper '{DEFAULT_MODEL}' on {device} "
            f"({compute_type}, {WORKER_COUNT} workers x {THREADS_PER_WORKER} threads)..."
        )
        get_whisper_model(DEFAULT_MODEL)
        print("[DrishtiVani] Model ready.")
    except Exception as exc:
        print(f"[DrishtiVani] Model preload skipped ({exc}); will load on first request.")
    yield
    JOB_EXECUTOR.shutdown(wait=False)
    LOADED_MODELS.clear()


app = FastAPI(title="DrishtiVani API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_audio_16k_mono(media_path: Path) -> tuple[np.ndarray, float]:
    """Decode video/audio to a 16kHz mono float32 NumPy array."""
    if FFMPEG_BIN:
        cmd = [
            FFMPEG_BIN,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(media_path),
            "-vn",
            "-sn",
            "-dn",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(SAMPLE_RATE),
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and res.stdout:
            audio = np.frombuffer(res.stdout, np.int16).flatten().astype(np.float32) / 32768.0
            duration = round(len(audio) / float(SAMPLE_RATE), 2)
            return audio, duration

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    with av.open(str(media_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio track found in the uploaded file.")
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise ValueError("Could not extract any audio frames from the uploaded file.")

    pcm = np.concatenate(chunks)
    audio = pcm.astype(np.float32) / 32768.0
    duration = round(len(audio) / float(SAMPLE_RATE), 2)
    return audio, duration


def devanagari_to_hinglish(text: str) -> str:
    """Convert Devanagari script runs to natural, readable Romanized Hinglish while preserving English."""
    if not re.search(r"[\u0900-\u097F]", text):
        return text

    def convert_run(match: re.Match) -> str:
        chunk = match.group(0)
        roman = transliterate(chunk, sanscript.DEVANAGARI, sanscript.ITRANS)
        roman = roman.replace("~N", "n").replace("N^", "n").replace(".N", "n").replace(".n", "n")
        roman = roman.replace("M", "n")
        roman = roman.replace("Ch", "chh")
        roman = roman.replace("Sh", "sh").replace("S", "sh")
        roman = roman.replace("GY", "gy").replace("j~n", "gy").replace("dny", "gy")
        roman = roman.replace("A", "aa").replace("I", "ee").replace("U", "oo")
        roman = roman.replace("RRi", "ri").replace("RRI", "ri")
        roman = roman.replace("T", "t").replace("D", "d").replace("N", "n")

        words = roman.split()
        cleaned = []
        for word in words:
            lower = word.lower()
            if lower in HINGLISH_WORD_NORM:
                lower = HINGLISH_WORD_NORM[lower]
            elif len(lower) >= 3 and lower.endswith("a") and not lower.endswith(("aa", "ia", "ya", "wa")):
                stripped = lower[:-1]
                lower = HINGLISH_WORD_NORM.get(stripped, stripped)
            cleaned.append(lower)
        return " ".join(cleaned)

    out = re.sub(r"[\u0900-\u097F]+(?:\s+[\u0900-\u097F]+)*", convert_run, text)
    out = out.replace("।", ".").replace("|", ".")
    out = re.sub(r"\s+([.,!?;:])", r"\1", out)
    return re.sub(r"\s+", " ", out).strip()


def detect_speech_language(
    model: WhisperModel,
    audio: np.ndarray,
    speech_intervals: list[dict],
) -> tuple[str, float, dict[str, Any]]:
    """
    Detect whether spoken content is English ('en'), Hindi ('hi'), or Hinglish ('hinglish').
    Samples up to 3 speech-active windows so silent/music intros do not cause misdetection.
    """
    if not speech_intervals:
        return "en", 0.5, {"whisper_lang": "en", "reason": "no_speech_detected"}

    # Pick up to 3 windows (~12s each) across early, middle, and late speech
    total_speech = len(speech_intervals)
    sample_indices = sorted({0, total_speech // 3, (2 * total_speech) // 3})
    probe_slices: list[np.ndarray] = []
    for idx in sample_indices:
        iv = speech_intervals[idx]
        start = iv["start"]
        end = min(iv["end"], start + 12 * SAMPLE_RATE)
        # Extend across adjacent intervals up to 12s
        cur_idx = idx + 1
        while (end - start) < 10 * SAMPLE_RATE and cur_idx < total_speech:
            next_iv = speech_intervals[cur_idx]
            if next_iv["start"] - end <= 2 * SAMPLE_RATE:
                end = min(next_iv["end"], start + 12 * SAMPLE_RATE)
                cur_idx += 1
            else:
                break
        if end - start >= int(1.0 * SAMPLE_RATE):
            probe_slices.append(audio[start:end])

    if not probe_slices:
        probe_audio = audio[: min(len(audio), 20 * SAMPLE_RATE)]
    else:
        probe_audio = np.concatenate(probe_slices)[: 30 * SAMPLE_RATE]

    top_lang, top_prob, all_probs = model.detect_language(probe_audio)
    prob_map = dict(all_probs or [])
    p_en = float(prob_map.get("en", 0.0))
    p_hi = float(prob_map.get("hi", 0.0)) + float(prob_map.get("ur", 0.0)) * 0.7

    # Fast lexical probe on the first speech slice (max 15s) to distinguish Hindi vs Hinglish vs English
    first_probe = probe_slices[0] if probe_slices else probe_audio[: 15 * SAMPLE_RATE]
    probe_segs, _ = model.transcribe(
        first_probe,
        task="transcribe",
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
        vad_filter=True,
    )
    probe_text = " ".join(s.text.strip() for s in probe_segs).strip()

    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", probe_text))
    latin_words = re.findall(r"\b[a-zA-Z]{2,}\b", probe_text)
    hinglish_hits = sum(1 for w in latin_words if w.lower() in HINGLISH_MARKERS)
    english_only_words = [w for w in latin_words if w.lower() not in HINGLISH_MARKERS]

    # Classify among en / hi / hinglish
    if top_lang in {"hi", "ur", "ne", "mr", "sa"} or p_hi > max(p_en, 0.25):
        # If substantial English technical/conversational words appear alongside Hindi -> Hinglish
        if (
            (len(english_only_words) >= 4 and devanagari_chars > 0)
            or (hinglish_hits >= 2 and len(latin_words) >= 4)
            or (p_en >= 0.18 and p_hi >= 0.25)
        ):
            detected = "hinglish"
            confidence = round(min(0.99, max(p_hi, p_en, float(top_prob))), 3)
        else:
            detected = "hi"
            confidence = round(float(prob_map.get("hi", top_prob)), 3)
    elif hinglish_hits >= 2 or (devanagari_chars >= 6 and len(english_only_words) >= 3):
        detected = "hinglish"
        confidence = round(max(p_en, p_hi, 0.75), 3)
    else:
        detected = "en"
        confidence = round(max(p_en, float(top_prob)), 3)

    return detected, confidence, {
        "whisper_top_lang": top_lang,
        "p_en": round(p_en, 3),
        "p_hi": round(p_hi, 3),
        "devanagari_chars": devanagari_chars,
        "latin_words": len(latin_words),
        "hinglish_markers": hinglish_hits,
    }


def build_speech_macro_chunks(
    speech_intervals: list[dict],
    total_samples: int,
    target_chunk_sec: float = 55.0,
    max_gap_sec: float = 3.5,
) -> list[tuple[int, int]]:
    """Group VAD speech intervals into silence-bounded macro-chunks for parallel transcription."""
    if not speech_intervals:
        return []

    target_samples = int(target_chunk_sec * SAMPLE_RATE)
    max_gap_samples = int(max_gap_sec * SAMPLE_RATE)

    chunks: list[tuple[int, int]] = []
    cur_start = speech_intervals[0]["start"]
    cur_end = speech_intervals[0]["end"]

    for iv in speech_intervals[1:]:
        gap = iv["start"] - cur_end
        projected_len = iv["end"] - cur_start
        if gap > max_gap_samples or projected_len > target_samples:
            chunks.append((max(0, cur_start), min(total_samples, cur_end)))
            cur_start = iv["start"]
            cur_end = iv["end"]
        else:
            cur_end = iv["end"]

    chunks.append((max(0, cur_start), min(total_samples, cur_end)))
    return chunks


def split_segment_into_sentences(
    raw_seg: Any,
    offset_sec: float,
    lang_mode: str,
) -> list[dict[str, Any]]:
    """Split a Whisper segment into crisp sentence-level cues using word timestamps when available."""
    raw_text = (raw_seg.text or "").strip()
    if not raw_text:
        return []

    words = getattr(raw_seg, "words", None) or []
    if not words:
        text = devanagari_to_hinglish(raw_text) if lang_mode == "hinglish" else raw_text
        return [
            {
                "start": round(offset_sec + float(raw_seg.start), 2),
                "end": round(offset_sec + float(raw_seg.end), 2),
                "text": text,
                "words": [],
            }
        ]

    cues: list[dict[str, Any]] = []
    buf_words: list[dict[str, Any]] = []

    def flush_buffer():
        if not buf_words:
            return
        joined = "".join(w["raw"] for w in buf_words).strip()
        if not joined:
            buf_words.clear()
            return
        if lang_mode == "hinglish":
            joined = devanagari_to_hinglish(joined)
        cues.append(
            {
                "start": round(buf_words[0]["start"], 2),
                "end": round(max(buf_words[-1]["end"], buf_words[0]["start"] + 0.1), 2),
                "text": joined,
                "words": [
                    {
                        "start": round(w["start"], 2),
                        "end": round(w["end"], 2),
                        "word": (
                            devanagari_to_hinglish(w["word"])
                            if lang_mode == "hinglish"
                            else w["word"]
                        ),
                    }
                    for w in buf_words
                ],
            }
        )
        buf_words.clear()

    for idx, w in enumerate(words):
        raw_w = w.word or ""
        stripped = raw_w.strip()
        if not stripped:
            continue
        w_start = offset_sec + float(w.start)
        w_end = offset_sec + float(w.end)
        buf_words.append({"raw": raw_w, "word": stripped, "start": w_start, "end": w_end})

        ends_sentence = bool(re.search(r"[.?!।]+[\"')\]]*$", stripped))
        # Avoid splitting on abbreviations/decimals if next token starts immediately
        if ends_sentence and len(buf_words) >= 2:
            flush_buffer()
        elif len(buf_words) >= 18 and idx < len(words) - 2:
            # Break overly long run-on speech at comma/pause or max length for readable captions
            if stripped.endswith((",", ";", ":")) or len(buf_words) >= 22:
                flush_buffer()

    flush_buffer()
    return cues


def format_srt_timestamp(seconds: float) -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    hours = millis // 3_600_000
    millis %= 3_600_000
    minutes = millis // 60_000
    millis %= 60_000
    secs = millis // 1000
    ms = millis % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt(segments: list[dict]) -> str:
    lines = []
    for idx, seg in enumerate(segments, start=1):
        start = format_srt_timestamp(seg["start"])
        end = format_srt_timestamp(seg["end"])
        text = seg["text"].strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def log_benchmark(row: dict):
    file_exists = LOG_FILE.exists()
    fieldnames = [
        "timestamp",
        "video_id",
        "filename",
        "language",
        "model_size",
        "video_duration_sec",
        "processing_time_sec",
        "realtime_factor_R",
        "segment_count",
        "status",
    ]
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def update_job(job_id: str, **fields: Any):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job.update(fields)


def run_transcription_job(job_id: str, media_path: Path, orig_name: str, lang_mode: str, model_size: str):
    """Execute audio decode, language detection, parallel VAD-aligned ASR, and artifact export."""
    t_start = time.perf_counter()
    try:
        update_job(job_id, status="processing", stage="waiting_for_model", progress_pct=2)
        with ASR_EXECUTION_LOCK:
            update_job(job_id, stage="extracting_audio", progress_pct=5)
            audio_array, video_duration = load_audio_16k_mono(media_path)
            model, resolved_model_size = get_whisper_model(model_size)

            update_job(job_id, stage="analyzing_speech", progress_pct=10)
            vad_opts = VadOptions(
                threshold=0.45,
                min_speech_duration_ms=250,
                min_silence_duration_ms=500,
                speech_pad_ms=250,
            )
            speech_intervals = get_speech_timestamps(
                audio_array, vad_options=vad_opts, sampling_rate=SAMPLE_RATE
            )

            lang_confidence = 1.0
            lang_details: dict[str, Any] = {"mode": lang_mode}
            if lang_mode == "auto":
                update_job(job_id, stage="detecting_language", progress_pct=14)
                resolved_lang, lang_confidence, lang_details = detect_speech_language(
                    model, audio_array, speech_intervals
                )
            else:
                resolved_lang = lang_mode

            update_job(
                job_id,
                stage="transcribing",
                progress_pct=18,
                detected_language=resolved_lang,
                language_confidence=lang_confidence,
            )

            transcribe_opts: dict[str, Any] = {
                "task": "transcribe",
                "beam_size": 1,
                "best_of": 1,
                "condition_on_previous_text": False,
                "vad_filter": True,
                "vad_parameters": {
                    "threshold": 0.45,
                    "min_silence_duration_ms": 450,
                    "speech_pad_ms": 200,
                },
                "word_timestamps": True,
                "no_speech_threshold": 0.6,
                "log_prob_threshold": -1.0,
            }

            if resolved_lang == "en":
                transcribe_opts["language"] = "en"
            elif resolved_lang == "hi":
                transcribe_opts["language"] = "hi"
                transcribe_opts["initial_prompt"] = (
                    "नमस्ते, आज के इस शैक्षिक व्याख्यान में हम विज्ञान और तकनीकी विषयों को समझेंगे।"
                )
            elif resolved_lang == "hinglish":
                transcribe_opts["language"] = "hi"
                transcribe_opts["initial_prompt"] = (
                    "Namaste students, aaj ke is lecture mein hum algorithm, science aur engineering concepts samjhenge."
                )

            macro_chunks = build_speech_macro_chunks(speech_intervals, len(audio_array))
            all_segments: list[dict[str, Any]] = []

            if macro_chunks:
                def transcribe_chunk(chunk_idx: int, s_idx: int, e_idx: int):
                    offset_sec = s_idx / float(SAMPLE_RATE)
                    slice_audio = audio_array[s_idx:e_idx]
                    raw_segs, _ = model.transcribe(slice_audio, **transcribe_opts)
                    chunk_cues: list[dict[str, Any]] = []
                    for rseg in raw_segs:
                        chunk_cues.extend(
                            split_segment_into_sentences(rseg, offset_sec, resolved_lang)
                        )
                    return chunk_idx, chunk_cues

                total_chunks = len(macro_chunks)
                completed_chunks = 0
                with ThreadPoolExecutor(max_workers=WORKER_COUNT) as pool:
                    futures = [
                        pool.submit(transcribe_chunk, idx, s_idx, e_idx)
                        for idx, (s_idx, e_idx) in enumerate(macro_chunks)
                    ]
                    for fut in as_completed(futures):
                        _, cues = fut.result()
                        all_segments.extend(cues)
                        completed_chunks += 1

                        # Keep live partial_segments sorted and numbered so the frontend updates incrementally
                        sorted_partial = sorted(all_segments, key=lambda s: (s["start"], s["end"]))
                        numbered_partial = [
                            {**seg, "id": i + 1} for i, seg in enumerate(sorted_partial)
                        ]
                        pct = 18 + int(round((completed_chunks / total_chunks) * 78))
                        update_job(
                            job_id,
                            progress_pct=min(96, pct),
                            partial_segments=numbered_partial,
                        )

            update_job(job_id, stage="finalizing", progress_pct=98)
            all_segments.sort(key=lambda s: (s["start"], s["end"]))
            segments = [{**seg, "id": i + 1} for i, seg in enumerate(all_segments)]

            srt_content = build_srt(segments)
            full_transcript = " ".join(s["text"] for s in segments).strip()

            srt_path = OUTPUT_DIR / f"{job_id}_drishtivani_{resolved_lang}.srt"
            txt_path = OUTPUT_DIR / f"{job_id}_drishtivani_{resolved_lang}.txt"
            srt_path.write_text(srt_content, encoding="utf-8")
            txt_path.write_text(full_transcript, encoding="utf-8")

            processing_time = round(time.perf_counter() - t_start, 3)
            rtf = round(processing_time / video_duration, 3) if video_duration > 0 else 0.0

            log_benchmark(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "video_id": job_id,
                    "filename": orig_name,
                    "language": resolved_lang,
                    "model_size": resolved_model_size,
                    "video_duration_sec": video_duration,
                    "processing_time_sec": processing_time,
                    "realtime_factor_R": rtf,
                    "segment_count": len(segments),
                    "status": "SUCCESS",
                }
            )

            result_payload = {
                "video_id": job_id,
                "filename": orig_name,
                "language_mode": lang_mode,
                "detected_language": resolved_lang,
                "language_confidence": lang_confidence,
                "language_details": lang_details,
                "model_size": resolved_model_size,
                "media_url": f"/api/jobs/{job_id}/media",
                "metrics": {
                    "video_duration_sec": video_duration,
                    "processing_time_sec": processing_time,
                    "realtime_factor_R": rtf,
                },
                "transcript": full_transcript,
                "segments": segments,
                "srt_content": srt_content,
                "downloads": {
                    "srt": f"/api/download/{srt_path.name}",
                    "txt": f"/api/download/{txt_path.name}",
                },
            }

            update_job(
                job_id,
                status="completed",
                stage="completed",
                progress_pct=100,
                partial_segments=segments,
                result=result_payload,
                finished_at=time.perf_counter(),
            )
    except Exception as exc:
        traceback.print_exc()
        update_job(
            job_id,
            status="failed",
            stage="failed",
            error=str(exc),
            finished_at=time.perf_counter(),
        )


def enqueue_job(media_path: Path, orig_name: str, lang_mode: str, model_size: str) -> dict[str, Any]:
    job_id = f"DV_{uuid.uuid4().hex[:8].upper()}"
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": orig_name,
            "media_path": str(media_path),
            "media_url": f"/api/jobs/{job_id}/media",
            "language_mode": lang_mode,
            "model_size": model_size,
            "status": "queued",
            "stage": "queued",
            "progress_pct": 0,
            "started_at": time.perf_counter(),
            "finished_at": None,
            "detected_language": None,
            "language_confidence": None,
            "partial_segments": [],
            "result": None,
            "error": None,
        }
    JOB_EXECUTOR.submit(run_transcription_job, job_id, media_path, orig_name, lang_mode, model_size)
    return {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "media_url": f"/api/jobs/{job_id}/media",
    }


@app.get("/api/health")
def health_check():
    device, compute_type = get_device_config()
    return {
        "status": "ok",
        "service": "DrishtiVani API (faster-whisper parallel VAD)",
        "ffmpeg_detected": bool(FFMPEG_BIN),
        "device": device,
        "compute_type": compute_type,
        "workers": WORKER_COUNT,
        "threads_per_worker": THREADS_PER_WORKER,
        "loaded_models": list(LOADED_MODELS.keys()),
        "cached_models": [m for m in SUPPORTED_MODELS if is_model_cached(m)],
    }


@app.get("/api/samples")
def list_samples():
    """List sample media files in backend/uploads/ for one-click testing."""
    samples = []
    if UPLOAD_DIR.exists():
        for entry in sorted(UPLOAD_DIR.iterdir(), key=lambda p: p.name):
            if entry.is_file() and entry.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}:
                samples.append(
                    {
                        "filename": entry.name,
                        "size_mb": round(entry.stat().st_size / (1024 * 1024), 2),
                        "media_url": f"/api/samples/{entry.name}/media",
                    }
                )
    return {"samples": samples}


@app.get("/api/samples/{filename}/media")
def stream_sample_media(filename: str):
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found")
    return FileResponse(path=target, filename=safe_name)


@app.post("/api/samples/process")
async def process_sample_video(
    filename: str = Form(...),
    language: Optional[str] = Form("auto"),
    model_size: Optional[str] = Form(DEFAULT_MODEL),
):
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Sample video '{safe_name}' not found.")

    lang_mode = (language or "auto").strip().lower()
    if lang_mode not in {"auto", "en", "hi", "hinglish"}:
        lang_mode = "auto"
    active_model = (model_size or DEFAULT_MODEL).strip().lower()
    return enqueue_job(target, safe_name, lang_mode, active_model)


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    language: Optional[str] = Form("auto"),
    model_size: Optional[str] = Form(DEFAULT_MODEL),
):
    orig_name = file.filename or "lecture.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Please upload MP4, MKV, MOV, WebM, AVI, MP3, WAV, or M4A.",
        )

    lang_mode = (language or "auto").strip().lower()
    if lang_mode not in {"auto", "en", "hi", "hinglish"}:
        lang_mode = "auto"
    active_model = (model_size or DEFAULT_MODEL).strip().lower()

    temp_id = f"DV_{uuid.uuid4().hex[:8].upper()}"
    video_path = UPLOAD_DIR / f"{temp_id}{ext}"

    bytes_written = 0
    with open(video_path, "wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            bytes_written += len(chunk)

    if bytes_written == 0:
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return enqueue_job(video_path, orig_name, lang_mode, active_model)


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        end_t = job["finished_at"] if job["finished_at"] is not None else time.perf_counter()
        elapsed_sec = round(end_t - job["started_at"], 1)
        return {
            "job_id": job["job_id"],
            "filename": job["filename"],
            "status": job["status"],
            "stage": job["stage"],
            "progress_pct": job["progress_pct"],
            "elapsed_sec": elapsed_sec,
            "detected_language": job["detected_language"],
            "language_confidence": job["language_confidence"],
            "language_mode": job["language_mode"],
            "media_url": job["media_url"],
            "partial_segments": job["partial_segments"],
            "result": job["result"],
            "error": job["error"],
        }


@app.get("/api/jobs/{job_id}/media")
def stream_job_media(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        media_path = Path(job["media_path"])
        filename = job["filename"]

    if not media_path.exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(path=media_path, filename=filename)


@app.post("/api/process-video")
async def process_video_sync(
    file: UploadFile = File(...),
    language: Optional[str] = Form("auto"),
    model_size: Optional[str] = Form(DEFAULT_MODEL),
):
    """Synchronous compatibility endpoint that waits for job completion and returns result."""
    job_info = await create_job(file=file, language=language, model_size=model_size)
    job_id = job_info["job_id"]
    while True:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job and job["status"] == "completed":
                return job["result"]
            if job and job["status"] == "failed":
                raise HTTPException(status_code=500, detail=f"Processing failed: {job['error']}")
        await asyncio.sleep(0.25)


@app.get("/api/download/{filename}")
def download_output(filename: str):
    safe_name = Path(filename).name
    target = OUTPUT_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path=target, filename=safe_name)