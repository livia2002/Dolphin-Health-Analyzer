"""
backend/main.py

FastAPI entrypoint for the Dolphin Health Analyzer clinical web backend.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.analysis import router as analysis_router

ALLOWED_ORIGINS = [
    "http://localhost:5173",
]

app = FastAPI(
    title="Dolphin Health Analyzer API",
    description=(
        "Clinical cetacean spirometry REST API supporting captive (in-water) and "
        "beached (stranding) respiratory analysis, Fahlman 2025 comparison, "
        "peak-preserving waveform decimation, and multi-sheet Excel export."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.include_router(analysis_router)
