"""
FastAPI server for the Maritime NLU interactive demo.
Serves the frontend and exposes the /api/predict endpoint.
"""
import base64
import binascii
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.nlu_service import load_model, predict
from demo.asr_service import get_asr_status, transcribe_audio
from demo.smcp_generator import generate as generate_smcp


class PredictRequest(BaseModel):
    text: str


class TranscribeRequest(BaseModel):
    audio_base64: str
    mime_type: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Server] Loading v2 model …")
    load_model()
    print("[Server] Model ready.")
    yield


app = FastAPI(title="Maritime NLU Demo", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/avoid")
async def avoid_page():
    return FileResponse(str(STATIC_DIR / "avoid.html"))


@app.get("/api/asr-status")
async def api_asr_status():
    return get_asr_status()


@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    nlu_result = predict(req.text)
    smcp_result = generate_smcp(nlu_result["intent"], nlu_result["entities"], raw_text=req.text)

    return {
        "input_text": req.text,
        "intent": nlu_result["intent"],
        "intent_confidence": nlu_result["intent_confidence"],
        "entities": nlu_result["entities"],
        "top_intents": dict(
            sorted(nlu_result["all_intents"].items(), key=lambda x: x[1], reverse=True)[:5]
        ),
        "smcp_en": smcp_result["smcp_en"],
        "smcp_zh": smcp_result["smcp_zh"],
        "boat_action": smcp_result["boat_action"],
    }


def _audio_suffix_from_mime(mime_type: Optional[str]) -> str:
    mapping = {
        "audio/webm": ".webm",
        "audio/webm;codecs=opus": ".webm",
        "audio/ogg": ".ogg",
        "audio/ogg;codecs=opus": ".ogg",
        "audio/wav": ".wav",
        "audio/wave": ".wav",
        "audio/x-wav": ".wav",
        "audio/mp4": ".mp4",
        "audio/m4a": ".m4a",
        "audio/mpeg": ".mp3",
    }
    return mapping.get((mime_type or "").lower(), ".webm")


@app.post("/api/transcribe")
async def api_transcribe(req: TranscribeRequest):
    payload = (req.audio_base64 or "").strip()
    if not payload:
        raise HTTPException(status_code=400, detail="Audio data is empty.")

    try:
        audio_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid audio data format.") from exc

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio data is empty.")

    temp_path = None
    try:
        with NamedTemporaryFile(delete=False, suffix=_audio_suffix_from_mime(req.mime_type)) as tmp:
            tmp.write(audio_bytes)
            temp_path = Path(tmp.name)

        result = transcribe_audio(temp_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {exc}") from exc
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("demo.server:app", host="0.0.0.0", port=8000, reload=False)
