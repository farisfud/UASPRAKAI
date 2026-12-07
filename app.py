"""Sistem Prediksi Risiko Penyakit Jantung - UAS Praktikum AI."""
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_jantung.pkl"
LOG_PATH = BASE_DIR / "logs" / "predictions.csv"

st.set_page_config(
    page_title="Prediksi Risiko Penyakit Jantung",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {max-width: 820px; padding-top: 2.2rem; padding-bottom: 3rem;}
    h1 {font-size: 1.75rem; font-weight: 650; letter-spacing: -0.01em;}
    h2, h3 {font-weight: 600;}
    .lead {color: #5b6673; font-size: 0.98rem; margin-top: -0.4rem; margin-bottom: 1.2rem;}
    .result-box {border: 1px solid #d9dee4; border-left: 6px solid var(--c);
                 border-radius: 6px; padding: 1.1rem 1.3rem; background: #fafbfc;}
    .result-box .label {font-size: 0.8rem; color: #5b6673; text-transform: uppercase;
                        letter-spacing: 0.06em;}
    .result-box .value {font-size: 2.3rem; font-weight: 700; color: var(--c); line-height: 1.15;}
    .result-box .cat {font-size: 1.05rem; font-weight: 600; color: #1c2530;}
    .bar {height: 10px; background: #e6eaee; border-radius: 5px; margin: 0.8rem 0 0.2rem;
          overflow: hidden;}
    .bar > div {height: 100%; background: var(--c); width: var(--w);}
    .note {font-size: 0.85rem; color: #5b6673;}
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]

LABELS = {
    "Age": "Usia",
    "Sex": "Jenis kelamin",
    "ChestPainType": "Tipe nyeri dada",
    "RestingBP": "Tekanan darah istirahat",
    "Cholesterol": "Kolesterol serum",
    "FastingBS": "Gula darah puasa",
    "RestingECG": "Hasil EKG istirahat",
    "MaxHR": "Detak jantung maksimum",
    "ExerciseAngina": "Angina akibat olahraga",
    "Oldpeak": "Oldpeak (depresi ST)",
    "ST_Slope": "Kemiringan segmen ST",
}

SEX = {"Laki-laki": "M", "Perempuan": "F"}
CHEST = {
    "Asimtomatik (ASY)": "ASY",
    "Nyeri non-angina (NAP)": "NAP",
    "Angina atipikal (ATA)": "ATA",
    "Angina tipikal (TA)": "TA",
}
ECG = {
    "Normal": "Normal",
    "Kelainan gelombang ST-T (ST)": "ST",
    "Hipertrofi ventrikel kiri (LVH)": "LVH",
}
ANGINA = {"Tidak": "N", "Ya": "Y"}
SLOPE = {"Naik (Up)": "Up", "Datar (Flat)": "Flat", "Turun (Down)": "Down"}
FBS = {"Tidak (<= 120 mg/dl)": 0, "Ya (> 120 mg/dl)": 1}

# Nilai acuan (pasien "tipikal") untuk analisis kontribusi per fitur
REFERENCE = {
    "Age": 54, "Sex": "M", "ChestPainType": "NAP", "RestingBP": 130,
    "Cholesterol": 238.0, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 138,
    "ExerciseAngina": "N", "Oldpeak": 0.5, "ST_Slope": "Up",
}


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH)


def predict_proba(model, row: dict) -> float:
    df = pd.DataFrame([row], columns=FEATURES)
    return float(model.predict_proba(df)[0, 1])


def risk_category(p: float):
    if p < 0.30:
        return "Risiko rendah", "#2e7d4f"
    if p < 0.60:
        return "Risiko sedang", "#b7791f"
    return "Risiko tinggi", "#b83232"


def feature_effects(model, row: dict, base_p: float) -> pd.DataFrame:
    """Selisih probabilitas bila satu fitur diganti nilai acuan (occlusion)."""
    out = []
    for f in FEATURES:
        alt = dict(row)
        alt[f] = REFERENCE[f]
        delta = base_p - predict_proba(model, alt)
        out.append({"Fitur": LABELS[f], "Kontribusi (poin persen)": round(delta * 100, 1)})
    df = pd.DataFrame(out)
    return df.reindex(df["Kontribusi (poin persen)"].abs().sort_values(ascending=False).index)


def log_prediction(row: dict, p: float, category: str):
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        rec = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row,
               "probability": round(p, 4), "category": category}
        pd.DataFrame([rec]).to_csv(
            LOG_PATH, mode="a", header=not LOG_PATH.exists(), index=False
        )
    except OSError:
        pass  # log bersifat opsional; jangan ganggu pengguna


def read_log() -> pd.DataFrame:
    if LOG_PATH.exists():
        try:
            return pd.read_csv(LOG_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


# ----------------------------------------------------------------- UI
st.title("Prediksi Risiko Penyakit Jantung")
st.markdown(
    '<p class="lead">Estimasi risiko berdasarkan 11 parameter klinis menggunakan '
    "model Random Forest. Hasil bersifat pendukung belajar, bukan diagnosis medis.</p>",
    unsafe_allow_html=True,
)

try:
    model = load_model()
except Exception as exc:
    st.error(
        "Model tidak dapat dimuat. Pastikan `model_jantung.pkl` ada di folder yang sama "
        "dengan `app.py` dan versi scikit-learn sesuai `requirements.txt`."
    )
    st.exception(exc)
    st.stop()

tab_pred, tab_mon, tab_info = st.tabs(["Prediksi", "Monitoring", "Tentang model"])

# ------------------------------------------------------------- Prediksi
with tab_pred:
    with st.form("form_pasien"):
        st.subheader("Data pasien")
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Usia (tahun)", 18, 100, 54)
            sex = st.selectbox("Jenis kelamin", list(SEX))
            chest = st.selectbox("Tipe nyeri dada", list(CHEST))
            bp = st.number_input("Tekanan darah istirahat (mm Hg)", 70, 220, 130)
            fbs = st.selectbox("Gula darah puasa > 120 mg/dl", list(FBS))
            chol_unknown = st.checkbox("Kadar kolesterol tidak diketahui")
            chol = st.number_input(
                "Kolesterol serum (mg/dl)", 80, 700, 240, disabled=chol_unknown,
                help="Jika tidak diketahui, centang kotak di atas; nilai diisi otomatis "
                     "dengan median data latih.",
            )
        with c2:
            ecg = st.selectbox("Hasil EKG istirahat", list(ECG))
            maxhr = st.number_input("Detak jantung maksimum (bpm)", 60, 220, 138)
            angina = st.selectbox("Angina akibat olahraga", list(ANGINA))
            oldpeak = st.number_input("Oldpeak (depresi ST)", -3.0, 7.0, 0.5, step=0.1,
                                      format="%.1f")
            slope = st.selectbox("Kemiringan segmen ST", list(SLOPE))
        submitted = st.form_submit_button("Hitung risiko", type="primary",
                                          width="stretch")

    if submitted:
        row = {
            "Age": age, "Sex": SEX[sex], "ChestPainType": CHEST[chest],
            "RestingBP": bp, "Cholesterol": np.nan if chol_unknown else float(chol),
            "FastingBS": FBS[fbs], "RestingECG": ECG[ecg], "MaxHR": maxhr,
            "ExerciseAngina": ANGINA[angina], "Oldpeak": float(oldpeak),
            "ST_Slope": SLOPE[slope],
        }
        p = predict_proba(model, row)
        cat, color = risk_category(p)
        log_prediction(row, p, cat)

        st.markdown(
            f"""
            <div class="result-box" style="--c:{color}; --w:{p*100:.1f}%;">
              <div class="label">Probabilitas penyakit jantung</div>
              <div class="value">{p*100:.1f}%</div>
              <div class="cat">{cat}</div>
              <div class="bar"><div></div></div>
              <div class="note">Ambang kategori: &lt; 30% rendah, 30-60% sedang, &ge; 60% tinggi.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Faktor yang memengaruhi hasil")
        st.caption(
            "Setiap fitur diganti dengan nilai acuan (pasien tipikal) lalu dilihat perubahan "
            "probabilitasnya. Nilai positif berarti fitur tersebut menaikkan risiko pada "
            "data yang Anda masukkan."
        )
        eff = feature_effects(model, row, p).head(6)
        st.bar_chart(eff.set_index("Fitur")["Kontribusi (poin persen)"], horizontal=True,
                     color="#1f4e79")
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(pd.DataFrame([row]), hide_index=True, width="stretch")

        if p >= 0.60:
            st.info("Hasil menunjukkan risiko tinggi. Konsultasikan dengan tenaga medis "
                    "untuk pemeriksaan lebih lanjut.")

    st.markdown(
        '<p class="note">Aplikasi ini adalah proyek pembelajaran dan tidak menggantikan '
        "pemeriksaan atau diagnosis dokter.</p>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------- Monitoring
with tab_mon:
    st.subheader("Monitoring penggunaan")
    st.caption(
        "Setiap prediksi dicatat (tanpa identitas pengguna) untuk memantau jumlah penggunaan, "
        "sebaran probabilitas, dan pergeseran data input dibanding data latih. Pada Streamlit "
        "Community Cloud, berkas log dapat tereset saat aplikasi di-restart."
    )
    log = read_log()
    if log.empty:
        st.info("Belum ada prediksi tercatat. Jalankan satu prediksi pada tab Prediksi.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah prediksi", len(log))
        m2.metric("Rata-rata probabilitas", f"{log['probability'].mean()*100:.1f}%")
        m3.metric("Proporsi risiko tinggi", f"{(log['category'] == 'Risiko tinggi').mean()*100:.0f}%")

        st.markdown("**Distribusi kategori risiko**")
        st.bar_chart(log["category"].value_counts(), color="#1f4e79")

        st.markdown("**Deteksi pergeseran data (input vs. data latih)**")
        stats = model.named_steps["preprocessor"].named_transformers_["num"]
        mean = stats.named_steps["scaler"].mean_
        scale = stats.named_steps["scaler"].scale_
        nums = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
        rows = []
        for f, mu, sd in zip(nums, mean, scale):
            cur = pd.to_numeric(log[f], errors="coerce").mean()
            z = (cur - mu) / sd if pd.notna(cur) else np.nan
            rows.append({
                "Fitur": LABELS[f], "Rerata data latih": round(mu, 2),
                "Rerata input": round(cur, 2) if pd.notna(cur) else None,
                "Selisih (satuan SD)": round(z, 2) if pd.notna(z) else None,
                "Status": "Perlu dicek" if pd.notna(z) and abs(z) > 1 else "Normal",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Status 'Perlu dicek' muncul bila rerata input menyimpang lebih dari 1 "
                   "simpangan baku dari data latih (indikasi data drift).")

        with st.expander("Riwayat prediksi terakhir"):
            st.dataframe(log.tail(20).iloc[::-1], hide_index=True, width="stretch")
        st.download_button("Unduh log (CSV)", log.to_csv(index=False).encode(),
                           "prediction_log.csv", "text/csv")

# ---------------------------------------------------------------- Tentang
with tab_info:
    st.subheader("Tentang model")
    st.markdown(
        """
        - **Algoritma:** Random Forest (200 pohon, kedalaman maksimum 5) dalam satu
          pipeline preprocessing.
        - **Preprocessing:** imputasi median dan standardisasi untuk fitur numerik;
          One-Hot Encoding untuk fitur kategorikal.
        - **Target:** 1 = ada penyakit jantung, 0 = tidak ada.
        - **Fitur input:** usia, jenis kelamin, tipe nyeri dada, tekanan darah istirahat,
          kolesterol, gula darah puasa, EKG istirahat, detak jantung maksimum, angina
          akibat olahraga, oldpeak, dan kemiringan segmen ST.
        """
    )
    st.subheader("Keterbatasan dan etika")
    st.markdown(
        """
        - Model dilatih pada dataset publik berukuran terbatas sehingga belum tentu
          mewakili seluruh populasi, termasuk populasi Indonesia.
        - Data tidak seimbang berdasarkan jenis kelamin; performa dapat berbeda antar kelompok.
        - Model tidak menggantikan diagnosis. Keputusan klinis harus oleh tenaga medis.
        - Aplikasi tidak menyimpan identitas pengguna; hanya parameter input dan hasil
          prediksi yang dicatat untuk monitoring.
        """
    )
