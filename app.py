import streamlit as st
import pandas as pd
import requests
import joblib
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# PAGE CONFIGURATION & CUSTOM STYLING
# ==========================================
st.set_page_config(page_title="Smart Agriculture IoT", page_icon="🌾", layout="centered")

st.markdown(
    """
    <style>
    /* Compact styling for sensor metrics */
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

    /* Prominent hero card for Crop Recommendation */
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
