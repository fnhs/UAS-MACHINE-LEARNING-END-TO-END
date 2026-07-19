"""
TAHAP 2 — Exploratory Data Analysis (EDA).

Menghasilkan minimal 5 grafik ke reports/ dan menjawab:
1. Bagaimana sebaran target (price)?
2. Di mana data bolong atau kotor?
3. Fitur mana yang paling berhubungan dengan harga?
4. Bagaimana hubungan umur kendaraan vs harga (non-linear)?
5. Distribusi harga per jenis bahan bakar / transmisi?

Jalankan: python src/eda.py
Output  : grafik PNG di reports/
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from load_data import muat_data

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# Pakai sampel agar EDA cepat pada dataset besar
N_SAMPLE = 50_000
RANDOM_STATE = 42


def parse_mpg(series: pd.Series) -> pd.Series:
    """Parse kolom mpg yang bisa berupa '32', '13-17', atau NaN → ambil rata-rata rentang."""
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

    # Kekotoran 1: baris duplikat
    df = df.drop_duplicates()

    # Kekotoran 2: harga tidak masuk akal (negatif, nol, atau ekstrem)
    df = df[(df["price"] > 500) & (df["price"] < 500_000)]

    # Kekotoran 3: mileage negatif atau ekstrem
    df = df[(df["mileage"].isna()) | (df["mileage"] >= 0)]
    df = df[df["mileage"] < 500_000]

    # Kekotoran 4: kolom mpg bertipe campuran string rentang ('13-17') dan angka
    if "mpg" in df.columns:
        df["mpg"] = parse_mpg(df["mpg"])

    # Buang kolom bocor dan tidak berguna
    kolom_buang = [
        "price_drop",       # LEAKAGE: turunan dari harga asal
        "model",            # terlalu banyak nilai unik → OHE meledak
        "engine",           # format string kompleks
        "exterior_color",   # terlalu banyak nilai unik
        "interior_color",   # terlalu banyak nilai unik
        "seller_name",      # identifier unik
        "seller_rating",    # info penjual, bukan fitur mobil
        "driver_rating",    # info pembeli
        "driver_reviews_num",
    ]
    df = df.drop(columns=[c for c in kolom_buang if c in df.columns])

    # Fitur turunan: umur kendaraan
    df["umur_tahun"] = 2024 - df["year"]

    return df


def plot_distribusi_target(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df["price"], bins=80, color="#4878CF", edgecolor="white")
    axes[0].set_title("Distribusi Harga Jual (Asli)")
    axes[0].set_xlabel("Harga (USD)")
    axes[0].set_ylabel("Frekuensi")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    axes[1].hist(np.log1p(df["price"]), bins=80, color="#6ACC65", edgecolor="white")
    axes[1].set_title("Distribusi Log(Harga Jual)")
    axes[1].set_xlabel("log(Harga + 1)")
    axes[1].set_ylabel("Frekuensi")

    fig.suptitle("Grafik 1 — Sebaran Target: Harga Jual Kendaraan Bekas", fontsize=13)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "01_distribusi_target.png", dpi=150)
    plt.close()
    print("Tersimpan: 01_distribusi_target.png")


def plot_missing_values(df_raw: pd.DataFrame) -> None:
    missing = df_raw.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]

    if missing.empty:
        print("Tidak ada nilai hilang — grafik dilewati")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(missing.index, missing.values, color="#D65F5F")
    ax.bar_label(bars, fmt="%d", padding=3)
    ax.set_title("Grafik 2 — Jumlah Nilai Hilang per Kolom")
    ax.set_xlabel("Jumlah baris dengan nilai hilang")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "02_missing_values.png", dpi=150)
    plt.close()
    print("Tersimpan: 02_missing_values.png")


def plot_korelasi_fitur(df: pd.DataFrame) -> None:
    num_cols = ["price", "umur_tahun", "mileage", "mpg"]
    num_cols = [c for c in num_cols if c in df.columns]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Grafik 3 — Heatmap Korelasi Fitur Numerik vs Harga")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "03_korelasi_heatmap.png", dpi=150)
    plt.close()
    print("Tersimpan: 03_korelasi_heatmap.png")


def plot_umur_vs_harga(df: pd.DataFrame) -> None:
    sampel = df.sample(min(10_000, len(df)), random_state=RANDOM_STATE)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(sampel["umur_tahun"], sampel["price"],
                    alpha=0.2, s=8, color="#4878CF")
    axes[0].set_title("Umur Kendaraan vs Harga (Skala Asli)")
    axes[0].set_xlabel("Umur (tahun)")
    axes[0].set_ylabel("Harga (USD)")

    axes[1].scatter(sampel["umur_tahun"], np.log1p(sampel["price"]),
                    alpha=0.2, s=8, color="#6ACC65")
    axes[1].set_title("Umur Kendaraan vs Log(Harga)")
    axes[1].set_xlabel("Umur (tahun)")
    axes[1].set_ylabel("log(Harga + 1)")

    fig.suptitle("Grafik 4 — Hubungan Non-Linear Umur vs Harga", fontsize=13)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "04_umur_vs_harga.png", dpi=150)
    plt.close()
    print("Tersimpan: 04_umur_vs_harga.png")


def plot_harga_per_kategori(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if "fuel_type" in df.columns:
        order_fuel = df.groupby("fuel_type")["price"].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x="fuel_type", y="price", order=order_fuel,
                    ax=axes[0], palette="Set2")
        axes[0].set_title("Harga per Jenis Bahan Bakar")
        axes[0].set_xlabel("Fuel Type")
        axes[0].set_ylabel("Harga (USD)")
        axes[0].tick_params(axis="x", rotation=30)
        axes[0].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    if "transmission" in df.columns:
        order_tr = df.groupby("transmission")["price"].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x="transmission", y="price", order=order_tr,
                    ax=axes[1], palette="Set3")
        axes[1].set_title("Harga per Jenis Transmisi")
        axes[1].set_xlabel("Transmission")
        axes[1].set_ylabel("Harga (USD)")
        axes[1].tick_params(axis="x", rotation=30)
        axes[1].yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))

    fig.suptitle("Grafik 5 — Distribusi Harga per Kategori", fontsize=13)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "05_harga_per_kategori.png", dpi=150)
    plt.close()
    print("Tersimpan: 05_harga_per_kategori.png")


def ringkasan_kekotoran(df_raw: pd.DataFrame, df_bersih: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("RINGKASAN KEKOTORAN DATA")
    print("=" * 60)

    duplikat = df_raw.duplicated().sum()
    print(f"1. Baris duplikat")
    print(f"   Deteksi : df.duplicated().sum() = {duplikat:,}")
    print(f"   Handling: drop_duplicates()")
    print()

    harga_outlier = ((df_raw["price"] <= 500) | (df_raw["price"] >= 500_000)).sum()
    print(f"2. Outlier harga ekstrem (≤$500 atau ≥$500.000)")
    print(f"   Deteksi : {harga_outlier:,} baris di luar rentang wajar")
    print(f"   Handling: filter baris dengan harga di [500, 500.000]")
    print()

    print(f"3. Kolom price_drop — DATA LEAKAGE")
    print(f"   Deteksi : price_drop = selisih harga asal vs harga kini")
    print(f"             Mengetahui nilai ini berarti sudah tahu harga -> bocor ke target")
    print(f"   Handling: kolom dibuang sebelum modeling")
    print()

    print(f"4. Kolom mpg bertipe campuran: angka tunggal ('32') dan rentang ('13-17')")
    print(f"   Deteksi : df['mpg'].dtype = object padahal seharusnya numerik")
    print(f"   Handling: ekstrak rata-rata rentang, simpan sebagai float")
    print()

    print(f"Baris sebelum bersih : {len(df_raw):,}")
    print(f"Baris setelah bersih : {len(df_bersih):,}")
    print("=" * 60)


def prakiraan() -> None:
    print("\n" + "=" * 60)
    print("TIGA PRAKIRAAN SEBELUM MODELING (diuji di Tahap 3)")
    print("=" * 60)
    print("P1: umur_tahun akan menjadi fitur terpenting karena depresiasi")
    print("    kendaraan berkorelasi kuat dengan usia.")
    print()
    print("P2: Model linear (Ridge) akan kalah dari Random Forest karena")
    print("    hubungan umur-harga bersifat melengkung, bukan linear.")
    print()
    print("P3: Kendaraan listrik (Electric) akan diprediksi lebih mahal")
    print("    daripada bensin karena harga pasarnya lebih tinggi.")
    print("=" * 60)


if __name__ == "__main__":
    df_raw = muat_data()

    print(f"Dataset asli: {len(df_raw):,} baris")
    print(f"\nDistribusi target (price):")
    print(df_raw["price"].describe().round(2))

    print(f"\nDuplikat: {df_raw.duplicated().sum():,}")
    print(f"\nNilai hilang:\n{df_raw.isna().sum()[df_raw.isna().sum() > 0]}")

    df = persiapkan_data(df_raw)
    sampel = df.sample(N_SAMPLE, random_state=RANDOM_STATE)

    plot_distribusi_target(sampel)
    plot_missing_values(df_raw)
    plot_korelasi_fitur(sampel)
    plot_umur_vs_harga(sampel)
    plot_harga_per_kategori(sampel)
    ringkasan_kekotoran(df_raw, df)
    prakiraan()

    print("\nEDA selesai. Semua grafik tersimpan di reports/")
