import streamlit as st
import pandas as pd
import requests
import joblib
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Smart Agriculture IoT", page_icon="🌾", layout="centered")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 8px 12px;
        border-radius: 8px;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        opacity: 0.8;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }
    .crop-hero {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
        border: 2px solid #52b788;
        border-radius: 16px;
        padding: 28px 24px;
        text-align: center;
        margin: 12px 0 20px 0;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }
    .crop-hero-label {
        font-size: 0.95rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #b7e4c7;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .crop-hero-name {
        font-size: 2.8rem;
        font-weight: 800;
        color: #ffffff;
        margin: 4px 0;
        line-height: 1.15;
    }
    .crop-hero-conf {
        font-size: 1.1rem;
        color: #d8f3dc;
        margin-top: 8px;
        font-weight: 500;
    }
    .alt-crop-title {
        font-size: 1.15rem;
        font-weight: 600;
        margin: 14px 0 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌾 Smart Agriculture IoT Dashboard")
st.caption("Siddaganga Institute of Technology - Project Demo")

CHANNEL_ID = "3509388"
READ_API_KEY = "BGVH3QTY90OAW9K3"
THINGSPEAK_URL = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds/last.json?api_key={READ_API_KEY}"

@st.cache_resource
def load_model():
    try:
        return joblib.load("karnataka_crop_model.pkl")
    except Exception:
        df = pd.read_csv("crop_dataset.csv")
        X = df[["N", "P", "K", "temperature", "humidity", "rainfall"]]
        y = df["label"]
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        return rf

if st.button("Fetch Live Sensor Data & Predict", type="primary"):
    with st.spinner("Fetching data from ThingSpeak cloud..."):
        try:
            model = load_model()
            response = requests.get(THINGSPEAK_URL, timeout=10)
            response.raise_for_status()
            data = response.json()

            n_val = float(data.get("field4") or 0)
            p_val = float(data.get("field5") or 0)
            k_val = float(data.get("field6") or 0)
            temp_val = float(data.get("field2") or 0)
            hum_val = float(data.get("field3") or 0)
            rain_val = float(data.get("field8") or 0)

            if rain_val == 0.0:
                rain_val = 600.0

            input_df = pd.DataFrame(
                [[n_val, p_val, k_val, temp_val, hum_val, rain_val]],
                columns=["N", "P", "K", "temperature", "humidity", "rainfall"],
            )

            predicted_crop = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            top_3_indices = probabilities.argsort()[-3:][::-1]
            top_conf = probabilities[top_3_indices[0]] * 100

            st.markdown("### 🎯 ML Crop Recommendation")
            st.markdown(
                f"""
                <div class="crop-hero">
                    <div class="crop-hero-label">🌟 Primary Recommended Crop</div>
                    <div class="crop-hero-name">{predicted_crop.upper()}</div>
                    <div class="crop-hero-conf">Model Confidence: <b>{top_conf:.1f}% match</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown('<div class="alt-crop-title">Top Viable Crops</div>', unsafe_allow_html=True)
            for i in top_3_indices:
                crop_name = model.classes_[i].capitalize()
                match_pct = probabilities[i] * 100
                c_label, c_bar = st.columns([1, 2])
                c_label.markdown(f"**{crop_name}** ({match_pct:.1f}%)")
                c_bar.progress(min(int(round(match_pct)), 100))

            st.divider()
            st.markdown("##### 📡 Live Field Conditions")

            col1, col2, col3 = st.columns(3)
            col1.metric("Nitrogen (N)", f"{n_val:.2f} kg/ha")
            col2.metric("Phosphorus (P₂O₅)", f"{p_val:.2f} kg/ha")
            col3.metric("Potassium (K₂O)", f"{k_val:.2f} kg/ha")

            col4, col5, col6 = st.columns(3)
            col4.metric("Temperature", f"{temp_val:.1f} °C")
            col5.metric("Humidity", f"{hum_val:.1f} %")
            col6.metric("Rainfall", f"{rain_val:.1f} mm")

        except Exception as e:
            st.error(f"Error: {e}")
