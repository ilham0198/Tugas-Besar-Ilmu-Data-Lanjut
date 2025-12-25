import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Judul dan Konfigurasi Halaman
st.set_page_config(page_title="Music Genre Classifier", layout="wide")
st.title("🎵 Dashboard Prediksi Genre Musik")
st.markdown("""
Aplikasi ini memprediksi genre musik berdasarkan karakteristik audio menggunakan model **Random Forest** yang telah dioptimasi.
""")

# 2. Fungsi untuk Memuat Model dan Data Pendukung
@st.cache_resource
def load_model_assets():
    # Pastikan file-file ini ada di folder yang sama dengan app.py
    model = joblib.load('best_random_forest_model.joblib')
    prep_data = joblib.load('preprocessed_data.joblib')
    return model, prep_data

try:
    model, prep_data = load_model_assets()
    scaler = prep_data['scaler']
    genre_mapping = prep_data['genre_mapping']
    feature_names = prep_data['feature_names']
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# 3. Sidebar untuk Input Fitur Audio
st.sidebar.header("🔧 Masukkan Parameter Audio")

def user_input_features():
    popularity = st.sidebar.slider('Popularity', 0.0, 100.0, 50.0)
    danceability = st.sidebar.slider('Danceability', 0.0, 1.0, 0.5)
    energy = st.sidebar.slider('Energy', 0.0, 1.0, 0.5)
    key = st.sidebar.selectbox('Key', list(range(12)))
    loudness = st.sidebar.slider('Loudness (dB)', -60.0, 0.0, -10.0)
    mode = st.sidebar.radio('Mode (0: Minor, 1: Major)', [0, 1])
    speechiness = st.sidebar.slider('Speechiness', 0.0, 1.0, 0.1)
    acousticness = st.sidebar.slider('Acousticness', 0.0, 1.0, 0.1)
    instrumentalness = st.sidebar.slider('Instrumentalness', 0.0, 1.0, 0.1)
    liveness = st.sidebar.slider('Liveness', 0.0, 1.0, 0.1)
    valence = st.sidebar.slider('Valence', 0.0, 1.0, 0.5)
    tempo = st.sidebar.number_input('Tempo (BPM)', 0.0, 250.0, 120.0)
    duration = st.sidebar.number_input('Duration (ms)', 0, 1000000, 200000)
    time_sig = st.sidebar.selectbox('Time Signature', [1, 3, 4, 5])

    # Feature Engineering (Harus sama dengan yang ada di notebook)
    artist_freq = 0.01  # Nilai default jika tidak ada input spesifik
    dance_energy = danceability * energy
    acoustic_vocal = acousticness * (1 - instrumentalness)
    tempo_loudness = tempo * (loudness + 60) / 100

    data = {
        'Popularity': popularity,
        'danceability': danceability,
        'energy': energy,
        'key': key,
        'loudness': loudness,
        'mode': mode,
        'speechiness': speechiness,
        'acousticness': acousticness,
        'instrumentalness': instrumentalness,
        'liveness': liveness,
        'valence': valence,
        'tempo': tempo,
        'duration_in min/ms': duration,
        'time_signature': time_sig,
        'artist_freq': artist_freq,
        'dance_energy': dance_energy,
        'acoustic_vocal': acoustic_vocal,
        'tempo_loudness': tempo_loudness
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# 4. Tampilan Utama
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Karakteristik yang Diinput")
    st.write(input_df.T.rename(columns={0: 'Nilai'}))

with col2:
    st.subheader("🔮 Hasil Prediksi")
    if st.button('Klik untuk Prediksi'):
        # Menyamakan urutan kolom fitur dengan saat training
        input_final = input_df[feature_names]
        
        # Scaling
        input_scaled = scaler.transform(input_final)
        
        # Prediksi
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        genre_final = genre_mapping[prediction[0]]
        
        st.success(f"### Genre Terdeteksi: **{genre_final}**")
        
        # Grafik Probabilitas
        st.write("#### Persentase Keyakinan Model:")
        proba_df = pd.DataFrame(prediction_proba, columns=[genre_mapping[i] for i in range(len(genre_mapping))])
        st.bar_chart(proba_df.T)

# 5. Footer Informasi Tugas Besar
st.divider()
st.info("💡 Aplikasi ini dibuat untuk memenuhi syarat Tugas Besar Ilmu Data Lanjut.")