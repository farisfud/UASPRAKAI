import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# Konfigurasi Halaman
st.set_page_config(
    page_title="Sistem Prediksi Risiko Penyakit Jantung",
    page_icon="🫀",
    layout="wide"
)

# Load Model Pipeline
@st.cache_resource
def load_model():
    return joblib.load('model_jantung.pkl')

model = load_model()
LOG_FILE = 'monitoring_log.csv'

# Fungsi menyimpan log prediksi untuk Monitoring (Poin 8 UAS)
def save_log(input_dict, pred_label, prob_risk):
    confidence = prob_risk if pred_label == 1 else (1 - prob_risk)
    log_entry = pd.DataFrame([{
        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Age': input_dict['Age'],
        'Sex': input_dict['Sex'],
        'ChestPainType': input_dict['ChestPainType'],
        'RestingBP': input_dict['RestingBP'],
        'Cholesterol': input_dict['Cholesterol'],
        'MaxHR': input_dict['MaxHR'],
        'Prediksi': 'Berisiko Tinggi' if pred_label == 1 else 'Risiko Rendah',
        'Probabilitas_Sakit (%)': round(prob_risk * 100, 2),
        'Confidence_Score (%)': round(confidence * 100, 2)
    }])
    
    if os.path.exists(LOG_FILE):
        log_entry.to_csv(LOG_FILE, mode='a', header=False, index=False)
    else:
        log_entry.to_csv(LOG_FILE, mode='w', header=True, index=False)

# Header Aplikasi
st.title("🫀 Sistem Prediksi Dini Risiko Penyakit Jantung")
st.caption("Proyek UAS Praktikum Kecerdasan Buatan — Kelompok 1")

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Risiko (Demo)",
    "📊 Monitoring Sistem",
    "ℹ️ Keterbatasan & Etika"
])

# ==========================================
# TAB 1: PREDIKSI RISIKO
# ==========================================
with tab1:
    st.subheader("Masukkan Data Parameter Klinis Pasien")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Usia (Tahun)", min_value=18, max_value=100, value=54)
        sex = st.selectbox("Jenis Kelamin (Sex)", options=["M", "F"], format_func=lambda x: "Laki-laki (M)" if x == "M" else "Perempuan (F)")
        chest_pain = st.selectbox(
            "Tipe Nyeri Dada (ChestPainType)",
            options=["ASY", "ATA", "NAP", "TA"],
            help="ASY: Asymptomatic, ATA: Atypical Angina, NAP: Non-Anginal Pain, TA: Typical Angina"
        )
        resting_bp = st.number_input("Tekanan Darah Istirahat (RestingBP - mmHg)", min_value=50, max_value=250, value=130)

    with col2:
        cholesterol = st.number_input("Kolesterol Serum (Cholesterol - mg/dl)", min_value=0, max_value=650, value=220, help="Isi 0 jika tidak diketahui (akan diimputasi otomatis)")
        fasting_bs = st.selectbox("Gula Darah Puasa > 120 mg/dl (FastingBS)", options=[0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
        resting_ecg = st.selectbox("Hasil EKG Istirahat (RestingECG)", options=["Normal", "ST", "LVH"])
        max_hr = st.number_input("Detak Jantung Maksimal (MaxHR)", min_value=60, max_value=220, value=140)

    with col3:
        exercise_angina = st.selectbox("Nyeri Dada Saat Olahraga (ExerciseAngina)", options=["N", "Y"], format_func=lambda x: "Tidak (N)" if x == "N" else "Ya (Y)")
        oldpeak = st.number_input("Oldpeak (Depresi ST)", min_value=-3.0, max_value=7.0, value=1.0, step=0.1)
        st_slope = st.selectbox("Kemiringan Segmen ST (ST_Slope)", options=["Flat", "Up", "Down"])

    st.markdown("---")
    if st.button("🚀 Prediksi Risiko Sekarang", type="primary", use_container_width=True):
        # Ubah 0 pada RestingBP/Cholesterol menjadi NaN agar diproses SimpleImputer di pipeline
        bp_val = np.nan if resting_bp == 0 else resting_bp
        chol_val = np.nan if cholesterol == 0 else cholesterol

        input_data = pd.DataFrame([{
            'Age': age,
            'Sex': sex,
            'ChestPainType': chest_pain,
            'RestingBP': bp_val,
            'Cholesterol': chol_val,
            'FastingBS': fasting_bs,
            'RestingECG': resting_ecg,
            'MaxHR': max_hr,
            'ExerciseAngina': exercise_angina,
            'Oldpeak': oldpeak,
            'ST_Slope': st_slope
        }])

        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        # Simpan ke log monitoring
        save_log(
            {'Age': age, 'Sex': sex, 'ChestPainType': chest_pain, 'RestingBP': resting_bp, 'Cholesterol': cholesterol, 'MaxHR': max_hr},
            pred,
            prob
        )

        # Tampilkan Hasil
        res_col1, res_col2 = st.columns([2, 1])
        with res_col1:
            if pred == 1:
                st.error(f"### ⚠️ Hasil: BERISIKO TINGGI Penyakit Jantung")
                st.write(f"Sistem mendeteksi probabilitas risiko sebesar **{prob*100:.1f}%**. Disarankan segera berkonsultasi dengan dokter spesialis jantung untuk pemeriksaan klinis lanjutan.")
            else:
                st.success(f"### ✅ Hasil: RISIKO RENDAH (Normal)")
                st.write(f"Sistem mendeteksi probabilitas risiko penyakit jantung sebesar **{prob*100:.1f}%** (Tingkat keyakinan normal: **{(1-prob)*100:.1f}%**). Tetap jaga pola hidup sehat.")
        
        with res_col2:
            st.metric(label="Skor Probabilitas Risiko", value=f"{prob*100:.1f}%")
            st.progress(float(prob))

        st.info("Catatan: Setiap hasil prediksi otomatis tercatat di tab **Monitoring Sistem**.")

# ==========================================
# TAB 2: MONITORING SISTEM (POIN 8 UAS)
# ==========================================
with tab2:
    st.subheader("📊 Pemantauan Performa & Log Prediksi Real-Time")
    st.write("Modul ini memantau distribusi input dan tingkat keyakinan (*confidence score*) model pada data baru di produksi untuk mendeteksi potensi penurunan performa (*data drift*).")

    if os.path.exists(LOG_FILE):
        df_log = pd.read_csv(LOG_FILE)
        
        m1, m2, m3 = st.columns(3)
        total_pred = len(df_log)
        risk_pct = (df_log['Prediksi'] == 'Berisiko Tinggi').mean() * 100
        avg_conf = df_log['Confidence_Score (%)'].mean()

        m1.metric("Total Prediksi Masuk", f"{total_pred} Kasus")
        m2.metric("Proporsi Berisiko Tinggi", f"{risk_pct:.1f}%")
        m3.metric("Rata-rata Confidence Score", f"{avg_conf:.1f}%")

        # Peringatan Monitoring Otomatis
        if avg_conf < 70.0:
            st.warning("⚠️ **Peringatan Monitoring:** Rata-rata *Confidence Score* turun di bawah 70%. Terdapat indikasi *data drift* atau pola pasien baru di luar distribusi data latih. Evaluasi ulang model disarankan.")
        else:
            st.success("✅ **Status Model Sehat:** Tingkat keyakinan prediksi berada dalam batas normal (≥ 70%).")

        st.markdown("#### Distribusi Hasil Prediksi")
        st.bar_chart(df_log['Prediksi'].value_counts())

        st.markdown("#### Riwayat Log Prediksi Terbaru")
        st.dataframe(df_log.iloc[::-1], use_container_width=True)

        # Tombol reset log jika diperlukan sebelum demo
        if st.button("🗑️ Reset Log Monitoring"):
            os.remove(LOG_FILE)
            st.rerun()
    else:
        st.info("Belum ada data log prediksi. Silakan jalankan prediksi di tab **Prediksi Risiko (Demo)** terlebih dahulu.")

# ==========================================
# TAB 3: KETERBATASAN & ETIKA (POIN 9 UAS)
# ==========================================
with tab3:
    st.subheader("⚖️ Keterbatasan Model & Pertimbangan Etika")
    st.markdown("""
    1. **Bukan Alat Diagnosis Medis Final:** Sistem ini dirancang sebagai alat bantu skrining awal (*Clinical Decision Support System*), bukan pengganti pemeriksaan fisik, EKG, atau diagnosis dokter spesialis.
    2. **Keterbatasan Dataset:** Model dilatih menggunakan *Heart Failure Prediction Dataset* (918 sampel) yang memiliki keterbatasan demografis dan tidak mencakup faktor risiko penting lainnya seperti riwayat merokok, pola makan, tingkat stres, dan riwayat genetik keluarga.
    3. **Risiko False Negative:** Dalam kasus medis, kesalahan memprediksi pasien sakit sebagai sehat (*False Negative*) memiliki dampak serius. Pengguna yang merasakan gejala nyeri dada akut tetap wajib segera mencari pertolongan medis meskipun hasil prediksi menunjukkan risiko rendah.
    4. **Privasi Data:** Aplikasi tidak meminta atau menyimpan nama, NIK, maupun identitas pribadi pengguna sehingga kerahasiaan data medis tetap terjaga.
    """)