"""
Local ASR service backed by faster-whisper.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Union

try:
    from faster_whisper import WhisperModel
except ImportError as exc:  # pragma: no cover - optional dependency
    WhisperModel = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "whisper"

_asr_model = None


def _get_model_name() -> str:
    return os.getenv("WHISPER_MODEL_SIZE", "medium")


def _get_device() -> tuple[str, str]:
    device = os.getenv("WHISPER_DEVICE", "").strip().lower()
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "").strip().lower()

    if device:
        return device, compute_type or ("float16" if device == "cuda" else "int8")

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.cuda.is_available():
        return "cuda", compute_type or "float16"

    return "cpu", compute_type or "int8"


def get_asr_status() -> dict[str, Any]:
    model_name = _get_model_name()
    if WhisperModel is None:
        return {
            "available": False,
            "loaded": False,
            "model_name": model_name,
            "detail": (
                "Whisper backend not installed. Run `pip install -r demo/requirements.txt` first. "
                "The model will be downloaded on first transcription."
            ),
        }

    return {
        "available": True,
        "loaded": _asr_model is not None,
        "model_name": model_name,
        "detail": "Whisper backend available.",
    }


def load_asr_model():
    global _asr_model
    if _asr_model is not None:
        return _asr_model

    if WhisperModel is None:
        raise RuntimeError(
            "Whisper backend not installed. Run `pip install -r demo/requirements.txt` first."
        ) from _IMPORT_ERROR

    model_name = _get_model_name()
    device, compute_type = _get_device()
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[ASR] Loading Whisper model '{model_name}' on {device} ({compute_type}) …")
    _asr_model = WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=str(DEFAULT_MODEL_DIR),
    )
    print("[ASR] Whisper model ready.")
    return _asr_model


def transcribe_audio(audio_path: Union[str, Path]) -> dict[str, Any]:
    model = load_asr_model()

    segments, info = model.transcribe(
        str(audio_path),
        language=os.getenv("WHISPER_LANGUAGE", "zh"),
        beam_size=int(os.getenv("WHISPER_BEAM_SIZE", "5")),
        vad_filter=True,
        initial_prompt="Maritime communication, anchorage, main channel, harbor, dock, patrol vessel, VHF, SMCP",
    )

    text = " ".join(segment.text.strip() for segment in segments if segment.text.strip()).strip()

    return {
        "text": text,
        "language": getattr(info, "language", None),
        "duration": getattr(info, "duration", None),
    }
