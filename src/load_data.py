"""
TAHAP 1 — Memuat dan menginspeksi dataset.

Jalankan: python src/load_data.py
Output  : ringkasan data ke stdout
"""
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "car_details.csv"


def muat_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}\n"
            "Pastikan file car_details.csv sudah ada di folder data/"
        )
    df = pd.read_csv(path)
    return df


def cetak_info(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("INFORMASI DATASET")
    print("=" * 60)
    print(f"Jumlah baris  : {len(df):,}")
    print(f"Jumlah kolom  : {df.shape[1]}")
    print()

    print("Tipe tiap kolom:")
    print(df.dtypes.to_string())
    print()

    print("Jumlah nilai hilang per kolom:")
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    ringkasan = pd.DataFrame({"jumlah": missing, "persen (%)": missing_pct})
    print(ringkasan.to_string())
    print()

    print("Statistik deskriptif (kolom numerik):")
    print(df.describe().round(2).to_string())
    print()

    print("Jumlah baris duplikat:", df.duplicated().sum())
    print("=" * 60)


if __name__ == "__main__":
    df = muat_data()
    cetak_info(df)
