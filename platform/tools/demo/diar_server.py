"""Speaker diarization service for the studio's call analysis: NVIDIA streaming Sortformer 4spk v2.1 (the production
engine's local diarizer, engine/azcall/sortformer_diarization.SortformerDiarizer) on the home PC's GPU, in its own NeMo
venv (~/azcall/venv-nemo) so the demo/TTS venv keeps its pins.

Why: the studio's ECAPA 2-way clustering merges both people on 8 kHz phone audio (7-10 of 30 owner gold clips came back
as one speaker); the production engine with Sortformer reached a role-attributed DER of 0.05 on the same clips.
POST /diarize  body = audio file (any format NeMo reads; WAV 16 kHz mono preferred)
  -> {"turns": [{"start", "end", "speaker"}], "speaker_count", "inference_sec", "strategy"}
GET /health -> {"status": "ready"|"loading"}
Run: AZCALL_SORTFORMER=<.nemo> venv-nemo/bin/uvicorn diar_server:app --host 127.0.0.1 --port 8097 (from tools/demo)
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[2]
if "azcall" not in sys.modules:  # import the one engine module without azcall/__init__ (full pipeline deps)
    pkg = types.ModuleType("azcall")
    pkg.__path__ = [str(ROOT / "engine" / "azcall")]  # type: ignore[attr-defined]
    sys.modules["azcall"] = pkg
from azcall.sortformer_diarization import SortformerDiarizer  # noqa: E402

MODEL = os.environ.get("AZCALL_SORTFORMER", str(Path.home() / "azcall/models/diar_streaming_sortformer_4spk-v2.1.nemo"))
app = FastAPI()
diarizer = SortformerDiarizer(MODEL)


@app.on_event("startup")
def warm() -> None:
    import torch  # noqa: PLC0415

    model = diarizer._load()
    if torch.cuda.is_available():
        model.to("cuda")


@app.get("/health")
def health():
    return {"status": "ready" if diarizer._model is not None else "loading", "model": MODEL}


@app.post("/diarize")
async def diarize(request: Request):
    body = await request.body()
    if len(body) < 1000:
        return JSONResponse({"error": "empty audio"}, status_code=400)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        f.write(body)
        f.flush()
        out = diarizer(f.name)
    d = out["diarization"]
    return {"turns": d["turns"], "speaker_count": d["speaker_count"], "inference_sec": out["inference_sec"],
            "strategy": d["strategy"]}
