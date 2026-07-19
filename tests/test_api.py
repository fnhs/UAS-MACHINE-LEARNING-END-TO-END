"""
TAHAP 5 — Test otomatis (6 test: 4 mekanis + 2 behavioral).

Jalankan: python -m pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app

PAYLOAD_VALID = {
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
}


# Fixture: buka TestClient sebagai context manager agar lifespan (muat model) berjalan
@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Test mekanis (4 test)
# ---------------------------------------------------------------------------

def test_health_returns_200(client):
    """GET /health harus mengembalikan status 200."""
    response = client.get("/health")
    assert response.status_code == 200


def test_predict_valid_returns_200_and_schema(client):
    """POST /predict-harga dengan input valid harus mengembalikan 200 dan skema benar."""
    response = client.post("/predict-harga", json=PAYLOAD_VALID)
    assert response.status_code == 200
    data = response.json()
    assert "harga_prediksi_usd" in data
    assert "keyakinan_interval" in data
    assert "model_versi" in data
    assert data["harga_prediksi_usd"] > 0
    assert data["keyakinan_interval"]["batas_bawah"] < data["harga_prediksi_usd"]
    assert data["keyakinan_interval"]["batas_atas"] > data["harga_prediksi_usd"]


def test_predict_missing_field_returns_422(client):
    """Input dengan field wajib hilang harus mengembalikan 422."""
    payload_tidak_lengkap = {"manufacturer": "Toyota", "year": 2019}
    response = client.post("/predict-harga", json=payload_tidak_lengkap)
    assert response.status_code == 422


def test_predict_invalid_enum_returns_422(client):
    """Input dengan nilai enum tidak dikenal harus mengembalikan 422."""
    payload_salah = {**PAYLOAD_VALID, "fuel_type": "Solar"}
    response = client.post("/predict-harga", json=payload_salah)
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Behavioral test (2 test) — menguji RELASI, bukan angka pasti
# ---------------------------------------------------------------------------

def test_kendaraan_tua_lebih_murah_dari_baru(client):
    """
    Behavioral: kendaraan tua dengan semua fitur lain identik
    harus diprediksi LEBIH MURAH daripada kendaraan baru.
    Menguji apakah model menangkap logika depresiasi kendaraan.
    """
    baru = {**PAYLOAD_VALID, "year": 2022, "mileage": 10_000}
    tua  = {**PAYLOAD_VALID, "year": 2008, "mileage": 10_000}

    harga_baru = client.post("/predict-harga", json=baru).json()["harga_prediksi_usd"]
    harga_tua  = client.post("/predict-harga", json=tua).json()["harga_prediksi_usd"]

    assert harga_tua < harga_baru, (
        f"Kendaraan 2008 seharusnya lebih murah dari 2022, "
        f"tapi prediksi: ${harga_tua:,.0f} >= ${harga_baru:,.0f}"
    )


def test_mileage_tinggi_lebih_murah_dari_mileage_rendah(client):
    """
    Behavioral: kendaraan dengan mileage tinggi (banyak dipakai)
    harus diprediksi LEBIH MURAH daripada yang mileage rendah,
    dengan semua fitur lain identik.
    """
    sedikit_km = {**PAYLOAD_VALID, "mileage": 5_000}
    banyak_km  = {**PAYLOAD_VALID, "mileage": 200_000}

    harga_rendah = client.post("/predict-harga", json=sedikit_km).json()["harga_prediksi_usd"]
    harga_tinggi = client.post("/predict-harga", json=banyak_km).json()["harga_prediksi_usd"]

    assert harga_tinggi < harga_rendah, (
        f"Kendaraan 200.000 mil seharusnya lebih murah dari 5.000 mil, "
        f"tapi prediksi: ${harga_tinggi:,.0f} >= ${harga_rendah:,.0f}"
    )
