# UAS Machine Learning End-to-End
**NIM:** 1003250034  
**Kasus:** B — Regresi: Estimasi Harga Kendaraan Bekas  
**Mata Kuliah:** Machine Learning End-to-End | Semester Ganjil 2026/2027  
**Institut:** Institut Teknologi Tangerang Selatan

---

## Deskripsi Masalah

Marketplace otomotif ingin menyarankan harga jual wajar kepada penjual kendaraan bekas.
Model memprediksi harga jual (numerik kontinu) berdasarkan fitur kendaraan seperti merek,
tahun, kilometer tempuh, jenis bahan bakar, dan transmisi.

Tantangan utama yang ditangani:
- Hubungan non-linear antara umur kendaraan dan harga (depresiasi eksponensial)
- Outlier harga ekstrem yang harus diidentifikasi dan ditangani

---

## Sumber & Lisensi Data

- **Dataset:** Used Cars Dataset by Andrei Novikov
- **Sumber:** https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset
- **Lisensi:** CC0 1.0 Universal (Public Domain)
- **Jumlah baris:** 762.091 baris
- **Kolom target:** `price` (harga jual dalam USD)

---

## Versi Lingkungan

| Library       | Versi  |
|---------------|--------|
| Python        | 3.10.0 |
| scikit-learn  | 1.4.2  |
| pandas        | 2.2.2  |
| numpy         | 1.26.4 |
| fastapi       | 0.111.0|
| uvicorn       | 0.30.0 |
| pydantic      | 2.12.5 |

---

## Mengapa data/ dan models/ tidak dikomit?

Dataset berukuran besar (beberapa MB) dan artefak model (.joblib) adalah file biner hasil
komputasi — keduanya dapat diproduksi ulang dari kode dan data sumber. Menyimpannya di git
akan membengkakkan ukuran repo dan menyebabkan konflik biner. Penguji dapat memproduksi
ulang seluruh isi kedua folder dengan mengikuti langkah di bawah.

Mengapa requirements-api.txt versi terkunci sementara requirements.txt tidak?
Lingkungan training boleh fleksibel karena hanya dipakai oleh pengembang. Lingkungan serving
harus identik persis dengan lingkungan saat model dilatih karena model .joblib adalah pickle
— meng-unpickle dengan versi sklearn berbeda bisa gagal diam-diam atau error saat predict.

---

## Langkah Menjalankan dari Nol

### 1. Clone & masuk folder
```bash
git clone <url-repo>
cd uas-ml-1003250034
```

### 2. Buat virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependensi
```bash
pip install -r requirements.txt
```

### 4. Siapkan dataset
Download dataset dari https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset,
lalu simpan file CSV ke folder `data/` dengan nama `car_details.csv`.

### 5. Jalankan pipeline lengkap

> **Catatan waktu:** `train.py` melakukan 5-fold CV + RandomizedSearchCV (8 iterasi × 3 fold)
> pada 80.000 sampel. Perkiraan waktu: **15–40 menit** tergantung spesifikasi mesin.

```bash
python src/load_data.py      # Tahap 1: muat & inspeksi data  (~5 detik)
python src/eda.py            # Tahap 2: EDA, grafik → reports/ (~1 menit)
python src/train.py          # Tahap 3: training + tuning      (~15–40 menit)
python src/evaluate.py       # Tahap 4: evaluasi test set      (~30 detik)
```

`models/model.joblib` dan `models/metadata.json` akan terbentuk otomatis setelah `train.py` selesai.
File model dikecualikan dari git (ukuran ~465 MB) dan harus diproduksi ulang dari kode.

### 6. Jalankan API
```bash
uvicorn app.main:app --reload
```
Buka http://localhost:8000/docs untuk Swagger UI.

### 7. Jalankan test
```bash
python -m pytest tests/ -v
```

---

## Contoh Pemanggilan API

### Prediksi berhasil (200)
```bash
curl -X POST "http://localhost:8000/predict-harga" \
  -H "Content-Type: application/json" \
  -d '{
    "manufacturer": "Toyota",
    "year": 2019,
    "mileage": 45000,
    "fuel_type": "Gasoline",
    "transmission": "Automatic",
    "drivetrain": "FWD",
    "mpg": 32.0,
    "accidents_or_damage": 0,
    "one_owner": 1,
    "personal_use_only": 1
  }'
```

**Respons:**
```json
{
  "harga_prediksi_usd": 18750.50,
  "keyakinan_interval": {"batas_bawah": 15937.93, "batas_atas": 21563.08},
  "model_versi": "1.0.0"
}
```

### Request tidak valid (422) — enum salah
```bash
curl -X POST "http://localhost:8000/predict-harga" \
  -H "Content-Type: application/json" \
  -d '{"manufacturer":"Toyota","year":2019,"mileage":45000,"fuel_type":"Solar","transmission":"Automatic","drivetrain":"FWD","mpg":32.0}'
```

**Respons 422:**
```json
{
  "detail": [{"type": "literal_error", "loc": ["body", "fuel_type"],
    "msg": "Input should be 'Gasoline', 'Diesel', 'Electric', 'Hybrid', 'Plug-In Hybrid' or 'E85 Flex Fuel'"}]
}
```
