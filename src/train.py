"""
TAHAP 3 — Training & perbandingan model.

Membandingkan 3 algoritma dengan 5-fold CV, lalu menyimpan
pipeline terbaik ke models/model.joblib.

Jalankan: python src/train.py
Output  : models/model.joblib, models/metadata.json
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from load_data import muat_data

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_SAMPLE = 80_000   # sampel dari 762K agar training tidak terlalu lama

FITUR_NUMERIK = ["umur_tahun", "mileage", "mpg"]
FITUR_KATEGORI = ["manufacturer", "fuel_type", "transmission", "drivetrain"]
FITUR_BOOL = ["accidents_or_damage", "one_owner", "personal_use_only"]
TARGET = "price"

KOLOM_BUANG = [
    "price_drop",        # LEAKAGE: turunan harga asal
    "model",             # terlalu banyak nilai unik
    "engine",            # format string kompleks
    "exterior_color",
    "interior_color",
    "seller_name",
    "seller_rating",
    "driver_rating",
    "driver_reviews_num",
    "year",              # diganti umur_tahun
]


def parse_mpg(series: pd.Series) -> pd.Series:
    """Parse kolom mpg: '32' → 32.0, '13-17' → 15.0, NaN → NaN."""
    def _parse(val):
        if pd.isna(val):
            return float("nan")
        s = str(val).strip()
        if "-" in s:
            parts = s.split("-")
            try:
                return (float(parts[0]) + float(parts[1])) / 2
            except ValueError:
                return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")
    return series.apply(_parse)


def persiapkan_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    df = df[(df["price"] > 500) & (df["price"] < 500_000)]
    df = df[df["mileage"] < 500_000]
    df["umur_tahun"] = 2024 - df["year"]

    # Kekotoran: mpg bertipe campuran string rentang ('13-17') dan angka
    if "mpg" in df.columns:
        df["mpg"] = parse_mpg(df["mpg"])

    # Boolean: ubah ke 0/1 jika berupa string Yes/No
    for col in FITUR_BOOL:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].str.strip().str.lower().map(
                    {"yes": 1, "no": 0, "true": 1, "false": 0}
                )

    df = df.drop(columns=[c for c in KOLOM_BUANG if c in df.columns])
    return df


def buat_dataset(df: pd.DataFrame):
    fitur = FITUR_NUMERIK + FITUR_KATEGORI + [c for c in FITUR_BOOL if c in df.columns]
    fitur = [c for c in fitur if c in df.columns]
    X = df[fitur].copy()
    y = df[TARGET].copy()
    return X, y


def buat_preprocessor(fitur_bool_ada: list) -> ColumnTransformer:
    num_semua = FITUR_NUMERIK + fitur_bool_ada

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, [c for c in num_semua if c in FITUR_NUMERIK + fitur_bool_ada]),
        ("cat", cat_pipe, FITUR_KATEGORI),
    ])


KANDIDAT = {
    "Ridge": Ridge(alpha=10.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=100, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE
    ),
}


def bandingkan_model(X_train: pd.DataFrame, y_train: pd.Series,
                     fitur_bool_ada: list) -> dict:
    preprocessor = buat_preprocessor(fitur_bool_ada)
    hasil = {}

    print(f"\n{'Model':<20} {'MAE Mean':>12} {'MAE Std':>10} {'R2 Mean':>10} {'R2 Std':>8}")
    print("-" * 65)

    for nama, model in KANDIDAT.items():
        print(f"  Melatih {nama}...", end=" ", flush=True)
        pipeline = Pipeline([("prep", preprocessor), ("model", model)])
        cv = cross_validate(
            pipeline, X_train, y_train,
            cv=CV_FOLDS,
            scoring=["neg_mean_absolute_error", "r2"],
            n_jobs=-1,
        )
        mae_mean = -cv["test_neg_mean_absolute_error"].mean()
        mae_std  =  cv["test_neg_mean_absolute_error"].std()
        r2_mean  =  cv["test_r2"].mean()
        r2_std   =  cv["test_r2"].std()

        hasil[nama] = dict(mae_mean=mae_mean, mae_std=mae_std,
                           r2_mean=r2_mean,   r2_std=r2_std)
        print(f"\r{nama:<20} {mae_mean:>12,.0f} {mae_std:>10,.0f} {r2_mean:>10.4f} {r2_std:>8.4f}")

    return hasil


def latih_model_terbaik(X_train, y_train, nama_model, fitur_bool_ada):
    preprocessor = buat_preprocessor(fitur_bool_ada)
    pipeline = Pipeline([("prep", preprocessor), ("model", KANDIDAT[nama_model])])
    pipeline.fit(X_train, y_train)
    return pipeline


if __name__ == "__main__":
    print("Memuat data...")
    df_raw = muat_data()
    df = persiapkan_data(df_raw)

    # Sampel agar cepat; tetap representatif
    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=RANDOM_STATE)
        print(f"Menggunakan sampel {N_SAMPLE:,} baris dari {len(df_raw):,} total")

    fitur_bool_ada = [c for c in FITUR_BOOL if c in df.columns]
    X, y = buat_dataset(df)

    # Split SEBELUM preprocessing apapun — anti-leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Simpan indeks test set
    with open(MODELS_DIR / "split_indices.json", "w") as f:
        json.dump({"test_index": X_test.index.tolist()}, f)

    # Bandingkan 3 model dengan 5-fold CV
    print("\n--- 5-Fold Cross-Validation pada data TRAIN ---")
    hasil_cv = bandingkan_model(X_train, y_train, fitur_bool_ada)

    nama_terbaik = min(hasil_cv, key=lambda k: hasil_cv[k]["mae_mean"])
    print(f"\nModel terbaik dari CV: {nama_terbaik}")

    # ── Hyperparameter Tuning dengan RandomizedSearchCV ──────────────────────
    print(f"\n--- Hyperparameter Tuning ({nama_terbaik}) ---")
    preprocessor_tune = buat_preprocessor(fitur_bool_ada)

    if nama_terbaik == "RandomForest":
        param_dist = {
            "model__n_estimators":  [100, 200, 300],
            "model__max_depth":     [10, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__max_features":  ["sqrt", "log2"],
        }
        base_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    elif nama_terbaik == "GradientBoosting":
        param_dist = {
            "model__n_estimators":  [100, 200, 300],
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_depth":     [3, 5, 7],
        }
        base_model = GradientBoostingRegressor(random_state=RANDOM_STATE)
    else:  # Ridge
        param_dist = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
        base_model = Ridge()

    pipe_tune = Pipeline([("prep", preprocessor_tune), ("model", base_model)])
    search = RandomizedSearchCV(
        pipe_tune, param_dist,
        n_iter=8, cv=3,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE, n_jobs=-1, verbose=1,
    )
    search.fit(X_train, y_train)
    pipeline_final = search.best_estimator_
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_mae_cv  = -search.best_score_

    print(f"Parameter terbaik : {best_params}")
    print(f"MAE terbaik (CV)  : ${best_mae_cv:,.0f}")

    t0 = time.time()
    durasi = time.time() - t0

    # Simpan pipeline utuh (bukan model telanjang)
    joblib.dump(pipeline_final, MODELS_DIR / "model.joblib")
    print(f"Pipeline tersimpan → models/model.joblib")

    y_pred_train = pipeline_final.predict(X_train)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    r2_train  = r2_score(y_train, y_pred_train)

    metadata = {
        "model_versi": "1.0.0",
        "nama_model": nama_terbaik,
        "fitur_numerik": FITUR_NUMERIK,
        "fitur_kategori": FITUR_KATEGORI,
        "fitur_bool": fitur_bool_ada,
        "target": TARGET,
        "n_sample": N_SAMPLE,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "durasi_training_detik": round(durasi, 2),
        "train_mae": round(mae_train, 2),
        "train_r2": round(r2_train, 4),
        "cv_hasil": {
            k: {m: round(v, 4) for m, v in vd.items()}
            for k, vd in hasil_cv.items()
        },
        "tuning_best_params": best_params,
        "tuning_best_mae_cv": round(best_mae_cv, 2),
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata tersimpan → models/metadata.json")
    print(f"\nTrain MAE: ${mae_train:,.0f} | Train R²: {r2_train:.4f}")
    print("Jalankan src/evaluate.py untuk evaluasi test set.")
