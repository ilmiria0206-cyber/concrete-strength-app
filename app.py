"""Aplikasi Streamlit: Prediksi Kuat Tekan Beton (Concrete Compressive Strength)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "concrete_pipeline.joblib"
INFO_PATH = BASE_DIR / "model" / "model_info.json"
DATA_PATH = BASE_DIR / "data" / "concrete.csv"

st.set_page_config(page_title="Prediksi Kuat Tekan Beton", page_icon="🏗️", layout="wide")

LABELS = {
    "cement": ("Semen (kg/m³)", "Cement"),
    "slag": ("Blast Furnace Slag (kg/m³)", "Slag"),
    "fly_ash": ("Fly Ash (kg/m³)", "Fly ash"),
    "water": ("Air (kg/m³)", "Water"),
    "superplasticizer": ("Superplasticizer (kg/m³)", "Superplasticizer"),
    "coarse_agg": ("Agregat Kasar (kg/m³)", "Coarse aggregate"),
    "fine_agg": ("Agregat Halus (kg/m³)", "Fine aggregate"),
    "age": ("Umur Beton (hari)", "Age"),
}


# ---------- Caching: model & data hanya dimuat sekali ----------
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_info(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def classify(strength: float) -> str:
    if strength < 20:
        return "Rendah (cocok untuk struktur non-struktural)"
    if strength < 40:
        return "Normal (umum untuk struktur gedung/rumah)"
    if strength < 60:
        return "Tinggi (high-strength concrete)"
    return "Sangat tinggi (ultra high-strength concrete)"


# ---------- Penanganan error: file model tidak ditemukan ----------
if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error(
        "❌ File model tidak ditemukan. Pastikan folder `model/` berisi "
        "`concrete_pipeline.joblib` dan `model_info.json` "
        "(jalankan `python train_model.py` terlebih dahulu)."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
    info = load_info(str(INFO_PATH))
except Exception as e:  # file rusak / versi library tidak cocok
    st.error(f"❌ Gagal memuat model: {e}")
    st.info("Kemungkinan versi scikit-learn berbeda. Cek `requirements.txt` dan README.")
    st.stop()

FEATURES = info["features"]
RANGES = info["feature_ranges"]

st.title("🏗️ Prediksi Kuat Tekan Beton")
st.caption("Regresi Machine Learning · Dataset Concrete Compressive Strength (UCI) · "
           f"Algoritma: {info['best_model']}")

tab_pred, tab_info = st.tabs(["🔮 Prediksi", "📊 Informasi Model"])

# =================== TAB PREDIKSI ===================
with tab_pred:
    st.subheader("Masukkan komposisi campuran beton")
    st.write("Nilai awal adalah median dataset. Rentang dataset ditampilkan di bawah tiap input.")

    with st.form("form_prediksi"):
        cols = st.columns(4)
        values = {}
        for i, feat in enumerate(FEATURES):
            lo, hi, med = RANGES[feat]
            label = LABELS[feat][0]
            with cols[i % 4]:
                if feat == "age":
                    values[feat] = st.number_input(
                        label, min_value=1, max_value=1000, value=int(med), step=1,
                        help=f"Rentang data latih: {int(lo)} – {int(hi)} hari")
                else:
                    values[feat] = st.number_input(
                        label, min_value=0.0, max_value=2000.0, value=float(med), step=1.0,
                        help=f"Rentang data latih: {lo:.1f} – {hi:.1f}")
                st.caption(f"Rentang data: {lo:g} – {hi:g}")
        submitted = st.form_submit_button("Prediksi Kuat Tekan", type="primary")

    if submitted:
        # ---------- Validasi input ----------
        errors, warnings = [], []
        total_binder = values["cement"] + values["slag"] + values["fly_ash"]
        if total_binder <= 0:
            errors.append("Total bahan pengikat (semen + slag + fly ash) tidak boleh 0.")
        if values["water"] <= 0:
            errors.append("Kadar air harus lebih dari 0.")
        if values["coarse_agg"] <= 0 or values["fine_agg"] <= 0:
            errors.append("Agregat kasar dan agregat halus harus lebih dari 0.")
        for feat in FEATURES:
            lo, hi, _ = RANGES[feat]
            if values[feat] < lo or values[feat] > hi:
                warnings.append(
                    f"**{LABELS[feat][1]}** = {values[feat]:g} berada di luar rentang data latih "
                    f"({lo:g} – {hi:g}); hasil prediksi bisa kurang akurat.")

        if errors:
            for e in errors:
                st.error("⚠️ " + e)
        else:
            for w in warnings:
                st.warning("⚠️ " + w)
            # ---------- Prediksi + penanganan error ----------
            try:
                X_new = pd.DataFrame([values])[FEATURES]
                pred = float(model.predict(X_new)[0])
                if pred != pred or pred < 0:  # NaN / negatif tidak masuk akal
                    raise ValueError(f"Hasil prediksi tidak valid ({pred}).")
            except Exception as e:
                st.error(f"❌ Prediksi gagal: {e}")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Prediksi Kuat Tekan", f"{pred:.2f} MPa")
                mae = info["metrics_best"]["test_mae"]
                c2.metric("Perkiraan rentang (± MAE)", f"{max(pred - mae, 0):.1f} – {pred + mae:.1f} MPa")
                c3.metric("Rasio air/pengikat", f"{values['water'] / total_binder:.2f}")
                st.success(f"Kategori: **{classify(pred)}**")

                # Visualisasi posisi prediksi terhadap distribusi dataset
                df = load_data(str(DATA_PATH))
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.hist(df["strength"], bins=30, color="#9ecae1", edgecolor="white")
                ax.axvline(pred, color="crimson", lw=2, label=f"Prediksi: {pred:.1f} MPa")
                ax.set_xlabel("Kuat tekan (MPa)")
                ax.set_ylabel("Jumlah sampel")
                ax.set_title("Posisi prediksi pada distribusi dataset")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)

# =================== TAB INFO MODEL ===================
with tab_info:
    st.subheader("Ringkasan Model")
    m = info["metrics_best"]
    a, b, c, d = st.columns(4)
    a.metric("Algoritma", info["best_model"])
    b.metric("R² (test)", f"{m['test_r2']:.3f}")
    c.metric("MAE (test)", f"{m['test_mae']:.2f} MPa")
    d.metric("RMSE (test)", f"{m['test_rmse']:.2f} MPa")

    st.markdown(
        f"""
- **Dataset**: Concrete Compressive Strength, {info['n_samples']} sampel, {len(FEATURES)} fitur numerik.
- **Target**: kuat tekan beton (MPa).
- **Pembagian data**: {info['train_size']} latih / {info['test_size']} uji (80:20, `random_state=42`).
- **Pipeline**: `StandardScaler` → `{info['best_model']}` (disimpan dengan joblib).
- **Dilatih pada**: {info['trained_on']}
"""
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Perbandingan model (R² data uji)**")
        comp = pd.DataFrame(
            {"R² test": {k: v["test_r2"] for k, v in info["metrics_all"].items()}})
        st.bar_chart(comp)
        st.dataframe(pd.DataFrame(info["metrics_all"]).T, width="stretch")
    with right:
        st.markdown("**Tingkat kepentingan fitur**")
        est = model.named_steps["model"]
        if hasattr(est, "feature_importances_"):
            imp = pd.Series(est.feature_importances_,
                            index=[LABELS[f][1] for f in FEATURES]).sort_values()
            st.bar_chart(imp)
        else:
            st.info("Model terpilih tidak memiliki feature importance.")

    with st.expander("Versi library saat model dilatih"):
        st.json(info["versions"])
