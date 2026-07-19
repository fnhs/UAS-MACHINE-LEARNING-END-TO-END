"""
TAHAP 4 — REST API dengan FastAPI.

Endpoint:
  GET  /               — info layanan
  GET  /health         — status server + model
  POST /predict-harga  — prediksi harga kendaraan bekas

Jalankan: uvicorn app.main:app --reload
"""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

state: dict = {"pipeline": None, "metadata": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "model.joblib"
    meta_path  = MODELS_DIR / "metadata.json"

    if model_path.exists():
        state["pipeline"] = joblib.load(model_path)
        logger.info("Model termuat dari %s", model_path)
    else:
        logger.warning("model.joblib tidak ditemukan — jalankan src/train.py dulu")

    if meta_path.exists():
        with open(meta_path) as f:
            state["metadata"] = json.load(f)
    yield
    state["pipeline"] = None
    state["metadata"] = None


app = FastAPI(
    title="API Estimasi Harga Kendaraan Bekas",
    description="UAS Machine Learning End-to-End — NIM 1003250034",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class InputKendaraan(BaseModel):
    manufacturer: str = Field(..., description="Merek kendaraan (Toyota, Honda, dll)", min_length=2)
    year: int = Field(..., ge=1990, le=2024, description="Tahun pembuatan")
    mileage: float = Field(..., ge=0, le=499_999, description="Kilometer/mil tempuh")
    fuel_type: Literal["Gasoline", "Diesel", "Electric", "Hybrid", "Plug-In Hybrid", "E85 Flex Fuel"] = Field(
        ..., description="Jenis bahan bakar"
    )
    transmission: Literal["Automatic", "Manual", "CVT", "Automated Manual"] = Field(
        ..., description="Jenis transmisi"
    )
    drivetrain: Literal["FWD", "AWD", "RWD", "4WD", "4X4"] = Field(
        ..., description="Jenis penggerak roda"
    )
    mpg: float = Field(..., ge=1.0, le=150.0, description="Efisiensi bahan bakar (mpg)")
    accidents_or_damage: Optional[int] = Field(0, ge=0, le=1, description="Ada kerusakan? (0=Tidak, 1=Ya)")
    one_owner: Optional[int] = Field(1, ge=0, le=1, description="Satu pemilik? (0=Tidak, 1=Ya)")
    personal_use_only: Optional[int] = Field(1, ge=0, le=1, description="Hanya pemakaian pribadi? (0=Tidak, 1=Ya)")

    model_config = {"json_schema_extra": {"example": {
        "manufacturer": "Toyota",
        "year": 2019,
        "mileage": 45000,
        "fuel_type": "Gasoline",
        "transmission": "Automatic",
        "drivetrain": "FWD",
        "mpg": 32.0,
        "accidents_or_damage": 0,
        "one_owner": 1,
        "personal_use_only": 1,
    }}}


class HasilPrediksi(BaseModel):
    harga_prediksi_usd: float
    keyakinan_interval: dict
    model_versi: str


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.get("/", summary="Info layanan")
def root():
    return {
        "layanan": "Estimasi Harga Kendaraan Bekas",
        "versi": "1.0.0",
        "nim": "1003250034",
        "dokumentasi": "/docs",
    }


@app.get("/health", summary="Status server & model")
def health():
    model_termuat = state["pipeline"] is not None
    meta = state["metadata"] or {}
    return {
        "status": "ok" if model_termuat else "degraded",
        "model_termuat": model_termuat,
        "model_nama": meta.get("nama_model", "unknown"),
        "model_versi": meta.get("model_versi", "unknown"),
        "test_mae_usd": meta.get("test_mae"),
        "test_r2": meta.get("test_r2"),
    }


@app.post("/predict-harga", response_model=HasilPrediksi, summary="Prediksi harga kendaraan bekas")
def predict_harga(body: InputKendaraan):
    if state["pipeline"] is None:
        raise HTTPException(status_code=503, detail="Model belum termuat. Jalankan src/train.py.")

    X = pd.DataFrame([{
        "umur_tahun":          2024 - body.year,
        "mileage":             body.mileage,
        "mpg":                 body.mpg,
        "manufacturer":        body.manufacturer,
        "fuel_type":           body.fuel_type,
        "transmission":        body.transmission,
        "drivetrain":          body.drivetrain,
        "accidents_or_damage": body.accidents_or_damage,
        "one_owner":           body.one_owner,
        "personal_use_only":   body.personal_use_only,
    }])

    harga = float(state["pipeline"].predict(X)[0])
    harga = max(harga, 0.0)
    margin = harga * 0.15

    logger.info("Prediksi | merk=%s tahun=%d mil=%.0f harga=$%.0f",
                body.manufacturer, body.year, body.mileage, harga)

    meta = state["metadata"] or {}
    return HasilPrediksi(
        harga_prediksi_usd=round(harga, 2),
        keyakinan_interval={
            "batas_bawah": round(harga - margin, 2),
            "batas_atas":  round(harga + margin, 2),
        },
        model_versi=meta.get("model_versi", "1.0.0"),
    )
