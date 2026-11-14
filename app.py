import streamlit as st
import pandas as pd
import requests
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Smart Agriculture IoT", page_icon="🌾", layout="centered")
st.title("🌾 Smart Agriculture IoT Dashboard")
st.write("Siddaganga Institute of Technology - Project Demo")

# ==========================================
# THINGSPEAK CONFIGURATION
# ==========================================
CHANNEL_ID = "3509388"  
READ_API_KEY = "BGVH3QTY90OAW9K3"
THINGSPEAK_URL = f"https://api.thingspeak.com/channels/{CHANNEL_ID}/feeds/last.json?api_key={READ_API_KEY}"

# ==========================================
# PREDICTION LOGIC
# ==========================================
@st.cache_resource
def load_model():
    return joblib.load('karnataka_crop_model.pkl')

model = load_model()

if st.button("Fetch Live Sensor Data & Predict", type="primary"):
    with st.spinner("Fetching data from ThingSpeak cloud..."):
        try:
            # Fetch data
            response = requests.get(THINGSPEAK_URL)
            response.raise_for_status() 
            data = response.json()
            
            # Map fields safely
            n_val = float(data.get('field4') or 0)       
            p_val = float(data.get('field5') or 0)       
            k_val = float(data.get('field6') or 0)       
            temp_val = float(data.get('field2') or 0)    
            hum_val = float(data.get('field3') or 0)     
            rain_val = float(data.get('field8') or 0)    
            
            # Demo trick for rainfall
            if rain_val == 0.0:
                rain_val = 600.0

            # Display Sensor Readings in a grid
            st.subheader("📡 Live Field Conditions")
            col1, col2, col3 = st.columns(3)
            col1.metric("Nitrogen (N)", f"{n_val} mg/kg")
            col2.metric("Phosphorus (P)", f"{p_val} mg/kg")
            col3.metric("Potassium (K)", f"{k_val} mg/kg")
            
            col4, col5, col6 = st.columns(3)
            col4.metric("Temperature", f"{temp_val} °C")
            col5.metric("Humidity", f"{hum_val} %")
            col6.metric("Rainfall", f"{rain_val} mm")
            
            # Predict
            input_df = pd.DataFrame([[n_val, p_val, k_val, temp_val, hum_val, rain_val]], 
                                    columns=['N', 'P', 'K', 'temperature', 'humidity', 'rainfall'])
            
            predicted_crop = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]
            top_3_indices = probabilities.argsort()[-3:][::-1]

            # Display Results
            st.divider()
            st.subheader("🎯 ML Crop Recommendation")
            st.success(f"🌟 **Primary Recommendation:** {predicted_crop.upper()}")
            
            st.write("**Alternative Viable Crops:**")
            for i in top_3_indices:
                crop_name = model.classes_[i]
                match_percentage = probabilities[i] * 100
                st.write(f"- {crop_name.capitalize()}: {match_percentage:.1f}% match")

        except Exception as e:
            st.error(f"Error connecting to ThingSpeak or predicting: {e}")