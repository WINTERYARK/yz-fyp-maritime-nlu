"""
FastAPI server for the Maritime NLU interactive demo.
Serves the frontend and exposes the /api/predict endpoint.
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.nlu_service import load_model, predict
from demo.smcp_generator import generate as generate_smcp


class PredictRequest(BaseModel):
    text: str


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


@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    nlu_result = predict(req.text)
    smcp_result = generate_smcp(nlu_result["intent"], nlu_result["entities"])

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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("demo.server:app", host="0.0.0.0", port=8000, reload=False)
