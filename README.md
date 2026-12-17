# 🏗️ Prediksi Kuat Tekan Beton (Streamlit)

Aplikasi web untuk memprediksi **kuat tekan beton (MPa)** dari komposisi campuran dan umur beton,
menggunakan model regresi Machine Learning. Dibuat untuk Tugas Praktikum 10.6 (Serialisasi Model, Streamlit, GitHub & Deployment).

🔗 **Aplikasi online**: _isi dengan URL streamlit.app Anda_

## Dataset
Concrete Compressive Strength (UCI) — 1030 sampel, 8 fitur numerik, 1 target.

| Fitur | Satuan |
|---|---|
| cement (semen) | kg/m³ |
| slag (blast furnace slag) | kg/m³ |
| fly_ash | kg/m³ |
| water (air) | kg/m³ |
| superplasticizer | kg/m³ |
| coarse_agg (agregat kasar) | kg/m³ |
| fine_agg (agregat halus) | kg/m³ |
| age (umur) | hari |
| **strength (target)** | MPa |

## Model
- Pipeline: `StandardScaler` → `GradientBoostingRegressor` (dipilih dari 3 kandidat berdasarkan R² cross-validation: Linear Regression, Random Forest, Gradient Boosting).
- Pembagian data 80:20 (`random_state=42`).
- Hasil data uji: **R² = 0.926, MAE = 2.83 MPa, RMSE = 4.35 MPa**.
- Model + preprocessing disimpan sebagai satu pipeline: `model/concrete_pipeline.joblib`.
- Metadata (metrik, rentang fitur, versi library): `model/model_info.json`.

### Versi library saat model dilatih
Python 3.12.3 · scikit-learn 1.9.1 · pandas 3.0.6 · numpy 2.5.4 · joblib 1.6.0

> File joblib harus dimuat dengan versi scikit-learn yang sama (1.9.1). Gunakan `requirements.txt` apa adanya.

## Fitur Aplikasi
- 8 input numerik dengan nilai awal median dataset.
- Validasi input (bahan pengikat/air/agregat tidak boleh 0, peringatan bila di luar rentang data latih).
- Model dimuat dengan caching (`st.cache_resource`).
- Penanganan error: file model tidak ditemukan, gagal memuat model, dan kegagalan prediksi.
- Hasil prediksi, perkiraan rentang (± MAE), rasio air/pengikat, kategori kekuatan, dan histogram posisi prediksi.
- Tab **Informasi Model**: algoritma, dataset, metrik, perbandingan model, dan feature importance.

## Struktur Proyek
```
├── app.py                 # aplikasi Streamlit
├── train_model.py         # pelatihan + serialisasi pipeline
├── requirements.txt
├── data/concrete.csv
└── model/
    ├── concrete_pipeline.joblib
    └── model_info.json
```

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
python train_model.py        # opsional, untuk melatih ulang model
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Upload folder ini ke repository GitHub **publik**.
2. Buka https://share.streamlit.io → **Create app** → pilih repository, branch `main`, main file `app.py`.
3. Di **Advanced settings**, pilih Python 3.12, lalu **Deploy**.
