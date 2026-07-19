"""
TAHAP 3 — Evaluasi model pada test set (disentuh SEKALI).

Jalankan: python src/evaluate.py
Output  : laporan metrik + grafik di reports/
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from load_data import muat_data
from train import (FITUR_NUMERIK, FITUR_KATEGORI, FITUR_BOOL, TARGET,
                   KOLOM_BUANG, N_SAMPLE, RANDOM_STATE, persiapkan_data, buat_dataset)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def muat_model():
    path = MODELS_DIR / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("model.joblib tidak ditemukan. Jalankan src/train.py dulu.")
    return joblib.load(path)


def plot_actual_vs_predicted(y_test, y_pred) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.2, s=8, color="#4878CF")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Prediksi sempurna")
    ax.set_xlabel("Harga Aktual (USD)")
    ax.set_ylabel("Harga Prediksi (USD)")
    ax.set_title("Grafik 6 — Aktual vs Prediksi (Test Set)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "06_actual_vs_predicted.png", dpi=150)
    plt.close()
    print("Tersimpan: 06_actual_vs_predicted.png")


def plot_residual(y_test, y_pred) -> None:
    residual = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(y_pred, residual, alpha=0.2, s=8, color="#D65F5F")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("Harga Prediksi (USD)")
    ax.set_ylabel("Residual (Aktual − Prediksi)")
    ax.set_title("Grafik 7 — Plot Residual")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "07_residual.png", dpi=150)
    plt.close()
    print("Tersimpan: 07_residual.png")


def analisis_kesalahan_terburuk(X_test, y_test, y_pred, n: int = 5) -> None:
    err = np.abs(y_test.values - y_pred)
    idx = np.argsort(err)[::-1][:n]
    print(f"\n{'='*60}")
    print(f"ANALISIS {n} KESALAHAN TERBURUK")
    print(f"{'='*60}")
    for rank, i in enumerate(idx, 1):
        row = X_test.iloc[i]
        print(f"\nRank {rank}: Error = ${err[i]:,.0f}")
        print(f"  Fitur   : umur={row.get('umur_tahun','?')}thn, "
              f"km={row.get('mileage','?'):,.0f}, "
              f"fuel={row.get('fuel_type','?')}, "
              f"transmisi={row.get('transmission','?')}")
        print(f"  Aktual  : ${y_test.iloc[i]:,.0f}")
        print(f"  Prediksi: ${y_pred[i]:,.0f}")


if __name__ == "__main__":
    df_raw = muat_data()
    df = persiapkan_data(df_raw)
    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=RANDOM_STATE)

    X, y = buat_dataset(df)

    split_path = MODELS_DIR / "split_indices.json"
    if split_path.exists():
        with open(split_path) as f:
            test_idx = json.load(f)["test_index"]
        test_idx = [i for i in test_idx if i in X.index]
        X_test = X.loc[test_idx]
        y_test = y.loc[test_idx]
    else:
        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    pipeline = muat_model()
    y_pred = pipeline.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2   = r2_score(y_test, y_pred)

    print("\n" + "=" * 60)
    print("HASIL EVALUASI TEST SET (disentuh sekali)")
    print("=" * 60)
    print(f"MAE  : ${mae:>10,.0f}")
    print(f"RMSE : ${rmse:>10,.0f}")
    print(f"R²   : {r2:>12.4f}")
    print()
    print("Justifikasi metrik utama (MAE):")
    print("  MAE dipilih karena satuan sama dengan harga (USD) sehingga")
    print("  mudah diinterpretasikan penjual: 'prediksi meleset rata-rata $X'.")
    print("  RMSE lebih sensitif terhadap outlier kendaraan mewah sehingga")
    print("  bisa menyesatkan. R² dipakai sebagai metrik pelengkap.")
    print("=" * 60)

    plot_actual_vs_predicted(y_test, y_pred)
    plot_residual(y_test, y_pred)
    analisis_kesalahan_terburuk(X_test, y_test, y_pred)

    meta_path = MODELS_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        meta.update({"test_mae": round(mae, 2), "test_rmse": round(rmse, 2), "test_r2": round(r2, 4)})
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print("\nMetadata diperbarui dengan hasil test set.")
