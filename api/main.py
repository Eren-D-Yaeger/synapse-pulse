"""
SynapsePulse FastAPI Server — Auditable Clinical & Research EEG Signal Pipeline.
Built specifically for NeuroHack Fall 2026 ("Rewiring Pathways: Innovative Neuroscience").
"""
from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.audit_store import add_annotation, init_db, list_audit_summary, log_epoch_run
from api.eeg_pipeline import analyze_eeg_epoch, generate_preset_epoch
from api.eval_neuro_benchmark import run_benchmark

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"

app = FastAPI(title="SynapsePulse EEG Workbench API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PRESET_IDS = [
    "alpha_rest_eyes_closed",
    "temporal_ied_spike",
    "eog_blink_artifact",
    "emg_jaw_clench_edge",
]

_BENCH_CACHE: Optional[Dict[str, Any]] = None


@app.on_event("startup")
def _startup() -> None:
    init_db()


class AnalyzeRequest(BaseModel):
    preset_id: str = "alpha_rest_eyes_closed"
    montage: str = "CAR"
    override_artifact: bool = False
    signals: Optional[List[List[float]]] = None


class AnnotationRequest(BaseModel):
    epoch_ref: str
    rater_a_label: str
    rater_b_label: str
    note: str = ""


@app.get("/api/v1/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "synapse-pulse", "sample_rate_hz": 256, "channels": 8}


@app.get("/api/v1/presets")
def presets() -> Dict[str, Any]:
    items = []
    for pid in PRESET_IDS:
        ep = generate_preset_epoch(pid)
        items.append({
            "preset_id": ep["preset_id"],
            "title": ep["title"],
            "clinical_note": ep["clinical_note"],
            "expected_status": ep["expected_status"],
        })
    return {"presets": items}


@app.post("/api/v1/analyze")
def analyze(req: AnalyzeRequest) -> Dict[str, Any]:
    try:
        ep = generate_preset_epoch(req.preset_id)
        sigs = req.signals if req.signals is not None else ep["signals"]
        result = analyze_eeg_epoch(sigs, montage=req.montage, override_artifact=req.override_artifact)
        run_id = log_epoch_run(req.preset_id, result)
        return {
            "run_id": run_id,
            "preset_id": req.preset_id,
            "title": ep["title"],
            "clinical_note": ep["clinical_note"],
            **result,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/annotations")
def create_annotation(req: AnnotationRequest) -> Dict[str, Any]:
    row_id = add_annotation(req.epoch_ref, req.rater_a_label, req.rater_b_label, req.note)
    return {"id": row_id, **list_audit_summary()}


@app.get("/api/v1/audit")
def get_audit() -> Dict[str, Any]:
    return list_audit_summary()


@app.get("/api/v1/benchmark")
def get_benchmark() -> Dict[str, Any]:
    global _BENCH_CACHE
    if _BENCH_CACHE is None:
        _BENCH_CACHE = run_benchmark()
    return _BENCH_CACHE


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
