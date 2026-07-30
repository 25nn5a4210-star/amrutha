import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.express as px
import pickle
import os

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Voice Pitch & Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)

# ---------------------------------------------------------
# FIXED VALUES DICTIONARY FOR VOICE LEVEL PROFILES
# ---------------------------------------------------------
VOICE_PROFILES = {
    "Very High Voice (Angry / Screaming)": {
        "Level": "Very High",
        "Average Pitch (F0)": "300 Hz – 600+ Hz",
        "Loudness (RMS Energy)": "0.0800 – 0.2500+ (Extremely High)",
        "Estimated Tempo": "135 – 180+ BPM (Fast)",
        "Zero Crossing Rate": "0.0800 – 0.1800 (High Friction / Harsh)",
        "Acoustic Characteristics": "Sharp spectral slope, high high-frequency energy distribution, high dynamic tension.",
        "Emotional Context": "Anger, Frustration, Shock, Loud Excitement, Panic",
        "Recommended Action": "De-escalation protocol required; flag for support agent takeover."
    },
    "Medium Voice (Happy / Natural)": {
        "Level": "Medium",
        "Average Pitch (F0)": "160 Hz – 300 Hz",
        "Loudness (RMS Energy)": "0.0300 – 0.0800 (Balanced)",
        "Estimated Tempo": "100 – 135 BPM (Moderate / Conversational)",
        "Zero Crossing Rate": "0.0400 – 0.0800 (Balanced Resonance)",
        "Acoustic Characteristics": "Stable fundamental frequencies (F0), balanced harmonic peaks, smooth envelope transitions.",
        "Emotional Context": "Happiness, Satisfaction, Professional Neutrality, Engaged Conversation",
        "Recommended Action": "Standard interaction flow; user speech is within optimal range."
    },
    "Small Voice (Sad / Whispering)": {
        "Level": "Small / Soft",
        "Average Pitch (F0)": "100 Hz – 160 Hz",
        "Loudness (RMS Energy)": "0.0080 – 0.0300 (Subdued / Quiet)",
        "Estimated Tempo": "75 – 100 BPM (Slower Pace)",
        "Zero Crossing Rate": "0.0200 – 0.0400 (Breathie / Low Energy)",
        "Acoustic Characteristics": "Attenuated higher harmonics, subtle micro-pitch inflections, longer inter-word pauses.",
        "Emotional Context": "Sadness, Whispering, Timidity, Hesitation, Low Confidence",
        "Recommended Action": "Enable noise suppression; amplify gain; offer supportive response tone."
    },
    "Very Slow Voice (Calm / Tired)": {
        "Level": "Very Slow",
        "Average Pitch (F0)": "50 Hz – 100 Hz (Deep / Flat)",
        "Loudness (RMS Energy)": "< 0.0080 (Extremely Low Energy)",
        "Estimated Tempo": "< 70 BPM (Very Slow Rate)",
        "Zero Crossing Rate": "< 0.0200 (Minimal Airflow Velocity)",
        "Acoustic Characteristics": "Narrow pitch variation range, prolonged speech pauses, minimal energy in upper bands.",
        "Emotional Context": "Calmness, Exhaustion, Fatigue, Meditation, Deep Lethargy",
        "Recommended Action": "Pace system prompts slowly; allow longer response timeout thresholds."
    }
}

# ---------------------------------------------------------
# LIBROSA FEATURE EXTRACTION PIPELINE
# ---------------------------------------------------------
def extract_live_values(file_path):
    """
    Extracts real numerical metrics (Hz, RMS, Tempo, ZCR, MFCCs) using Librosa.
    """
    y, sr = librosa.load(file_path, duration=3, offset=0.5)

    # 1. Fundamental Pitch (F0) via PyIN
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
    valid_f0 = f0[~np.isnan(f0)]
    mean_pitch = np.mean(valid_f0) if len(valid_f0) > 0 else 0.0

    # 2. RMS Energy (Loudness)
    rms = np.mean(librosa.feature.rms(y=y))

    # 3. Tempo (BPM)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = tempo[0]

    # 4. Zero Crossing Rate (ZCR)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))

    # 5. Extract Features for Classifier (180 Total Length)
    mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    stft = np.abs(librosa.stft(y))
    chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)

    feature_vector = np.hstack((mfcc, chroma, mel))

    return y, sr, feature_vector, mean_pitch, rms, float(tempo), zcr

# ---------------------------------------------------------
# APPLICATION DASHBOARD UI
# ---------------------------------------------------------
st.title("🎙️ Voice Level & Speech Emotion Classifier")
st.markdown("Analyze vocal audio files to compute exact **Pitch (Hz)**, **Loudness (RMS)**, **Tempo (BPM)**, and **Zero Crossing Rates (ZCR)**.")

st.sidebar.header("🕹️ Controls & Audio Input")

@st.cache_resource
def load_trained_model():
    if os.path.exists("emotion_model.pkl"):
        with open("emotion_model.pkl", "rb") as f:
            return pickle.load(f)
    return None

model = load_trained_model()

if model is None:
    st.error("⚠️ Model file `emotion_model.pkl` not found! Please run `python train_model.py` first.")
    st.stop()

uploaded_file = st.sidebar.file_uploader("Upload audio file (.wav, .mp3)", type=["wav", "mp3"])

if uploaded_file is not None:
    temp_path = "temp_uploaded_audio.wav"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.sidebar.audio(temp_path, format="audio/wav")

    # Extract Live Metrics
    y, sr, feature_vector, pitch_hz, rms_val, tempo_bpm, zcr_val = extract_live_values(temp_path)

    # Run Prediction
    probs = model.predict_proba([feature_vector])[0]
    classes = model.classes_
    predicted_category = classes[np.argmax(probs)]

    st.subheader(f"Detected Category: **{predicted_category}**")

    # Display Live Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Average Pitch (F0)", f"{pitch_hz:.1f} Hz")
    m2.metric("Loudness (RMS)", f"{rms_val:.4f}")
    m3.metric("Tempo", f"{tempo_bpm:.1f} BPM")
    m4.metric("Zero Crossing Rate", f"{zcr_val:.4f}")

    st.markdown("---")

    # Display Visualizations
    col1, col2 = st.columns(2)

    with col1:
        st.write("### 📈 Signal Waveform")
        fig, ax = plt.subplots(figsize=(6, 3))
        librosa.display.waveshow(y, sr=sr, ax=ax, color='#1E88E5')
        ax.set_title("Audio Amplitude Curve")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)

    with col2:
        st.write("### 🎨 Mel Spectrogram")
        fig, ax = plt.subplots(figsize=(6, 3))
        S = librosa.feature.melspectrogram(y=y, sr=sr)
        S_dB = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        ax.set_title("Frequency Energy Density")
        st.pyplot(fig)

    st.markdown("---")

    # Confidence Plot
    st.write("### 📊 Classification Confidence Distribution")
    fig_bar = px.bar(
        x=classes,
        y=probs * 100,
        labels={'x': 'Voice Category', 'y': 'Confidence (%)'},
        color=classes,
        title="Model Probability Scores"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------
# CLICKABLE VOICE PROFILES & FIXED DETAIL VALUES
# ---------------------------------------------------------
st.header("📋 Click & Inspect Voice Category Reference Profile")
st.write("Select any voice category from the drop-down below to view its fixed baseline threshold values:")

selected_name = st.selectbox(
    "Click a voice type to see exact parameter values:",
    list(VOICE_PROFILES.keys())
)

if selected_name:
    details = VOICE_PROFILES[selected_name]

    st.success(f"### Detailed Technical Values: {selected_name}")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(f"**🔊 Level Intensity:** `{details['Level']}`")
        st.markdown(f"**🎼 Pitch Range (F0):** `{details['Average Pitch (F0)']}`")
        st.markdown(f"**⚡ Loudness (RMS Energy):** `{details['Loudness (RMS Energy)']}`")
        st.markdown(f"**⏱️ Tempo Speed:** `{details['Estimated Tempo']}`")

    with col_b:
        st.markdown(f"**🌊 Zero Crossing Rate (ZCR):** `{details['Zero Crossing Rate']}`")
        st.markdown(f"**🔬 Acoustic Signature:** {details['Acoustic Characteristics']}")
        st.markdown(f"**🎭 Associated Emotions:** {details['Emotional Context']}")
        st.markdown(f"**💡 System Recommendation:** {details['Recommended Action']}")