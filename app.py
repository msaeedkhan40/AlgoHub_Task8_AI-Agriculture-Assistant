"""
AI Agriculture Assistant - Streamlit Dashboard
==============================================
Interactive dashboard featuring:
1. Crop Recommendation Tab
2. Fertilizer Recommendation Tab
3. Crop Yield Prediction Tab (with Multi-Model comparison)
4. Disease Prediction Tab
5. Analytics & Model Performance Tab
"""

import os
import json
import time
import requests
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Optional import for streamlit-option-menu (renders inside its own iframe;
# we give it a fully OPAQUE dark background below so the iframe's white page
# never shows through).
try:
    from streamlit_option_menu import option_menu
except ImportError:
    option_menu = None

# --- CONSTANTS & CONFIG ---
st.set_page_config(
    page_title='AgriIntellect AI',
    page_icon='🌾',
    layout='wide',
    initial_sidebar_state='expanded'
)

API_URL = "http://127.0.0.1:8000/api/v1"
MODELS_DIR = "models"

# Standard Categories matching generators
REGIONS = ['Punjab', 'Sindh', 'Khyber Pakhtunkhwa', 'Balochistan', 'Gilgit-Baltistan', 'Azad Jammu & Kashmir', 'Islamabad Capital Territory', 'Multan', 'Faisalabad', 'Lahore', 'Bahawalpur', 'Rahim Yar Khan', 'Sahiwal', 'Sargodha', 'Dera Ghazi Khan', 'Muzaffargarh', 'Larkana', 'Hyderabad', 'Sukkur', 'Peshawar']
CROPS = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean', 'Barley', 'Potato', 'Groundnut', 'Mustard']
SEASONS = ['Kharif', 'Rabi', 'Whole Year']
SOIL_TYPES = ['Alluvial', 'Black', 'Red', 'Laterite', 'Sandy', 'Clay', 'Loam']
SYMPTOMS_1 = ['None', 'Yellowing', 'Spots', 'Wilting', 'Mold', 'Stunting']
SYMPTOMS_2 = ['None', 'Necrosis', 'Lesions', 'Rust', 'Decay', 'Curling']
PLANT_PARTS = ['Leaves', 'Stem', 'Fruit', 'Root']

# --- LOCAL PREDICTION FALLBACK CLASS ---
# If the API backend is not running, we load the models directly in Streamlit to ensure it always works!
class LocalModelInference:
    def __init__(self):
        self.is_loaded = False
        self.crop_models = {}
        self.fert_models = {}
        self.yield_models = {}
        self.disease_models = {}
        self.crop_scaler = None
        self.crop_le = None
        self.fert_scaler = None
        self.fert_soil_le = None
        self.fert_crop_le = None
        self.fert_label_le = None
        self.yield_scaler = None
        self.yield_encoders = None
        self.yield_features = []
        self.disease_scaler = None
        self.disease_encoders = None
        self.disease_label_le = None
        self.metrics = {}

    def load(self):
        try:
            # Check if models exist
            if not os.path.exists(os.path.join(MODELS_DIR, "crop_scaler.pkl")):
                return False
                
            self.crop_scaler = joblib.load(os.path.join(MODELS_DIR, "crop_scaler.pkl"))
            self.crop_le = joblib.load(os.path.join(MODELS_DIR, "crop_label_encoder.pkl"))
            self.fert_scaler = joblib.load(os.path.join(MODELS_DIR, "fert_scaler.pkl"))
            self.fert_soil_le = joblib.load(os.path.join(MODELS_DIR, "fert_soil_encoder.pkl"))
            self.fert_crop_le = joblib.load(os.path.join(MODELS_DIR, "fert_crop_encoder.pkl"))
            self.fert_label_le = joblib.load(os.path.join(MODELS_DIR, "fert_label_encoder.pkl"))
            self.yield_scaler = joblib.load(os.path.join(MODELS_DIR, "yield_scaler.pkl"))
            self.yield_encoders = joblib.load(os.path.join(MODELS_DIR, "yield_encoders.pkl"))
            self.yield_features = joblib.load(os.path.join(MODELS_DIR, "yield_features.pkl"))
            self.disease_scaler = joblib.load(os.path.join(MODELS_DIR, "disease_scaler.pkl"))
            self.disease_encoders = joblib.load(os.path.join(MODELS_DIR, "disease_encoders.pkl"))
            self.disease_label_le = joblib.load(os.path.join(MODELS_DIR, "disease_label_encoder.pkl"))
            
            for m in ['random_forest', 'xgboost', 'lightgbm', 'deep_learning']:
                self.crop_models[m] = joblib.load(os.path.join(MODELS_DIR, f"crop_{m}.pkl"))
                self.fert_models[m] = joblib.load(os.path.join(MODELS_DIR, f"fert_{m}.pkl"))
                self.yield_models[m] = joblib.load(os.path.join(MODELS_DIR, f"yield_{m}.pkl"))
                self.disease_models[m] = joblib.load(os.path.join(MODELS_DIR, f"disease_{m}.pkl"))

            metrics_path = os.path.join(MODELS_DIR, "model_metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)
                    
            self.is_loaded = True
            return True
        except Exception as e:
            st.error(f"Local model loading failed: {e}")
            return False

    def predict_crop(self, n, p, k, temp, hum, ph, rain, model_name):
        m_key = model_name.lower().replace(" ", "_")
        model = self.crop_models[m_key]
        scaled = self.crop_scaler.transform(pd.DataFrame([{'n': n, 'p': p, 'k': k, 'temperature': temp, 'humidity': hum, 'ph': ph, 'rainfall': rain}]))
        pred_idx = model.predict(scaled)[0]
        crop = self.crop_le.inverse_transform([pred_idx])[0]
        conf = float(np.max(model.predict_proba(scaled)[0])) if hasattr(model, "predict_proba") else None
        return crop, conf

    def predict_fert(self, temp, hum, moist, soil, crop, n, p, k, model_name):
        m_key = model_name.lower().replace(" ", "_")
        model = self.fert_models[m_key]
        
        try:
            soil_encoded = self.fert_soil_le.transform([soil])[0]
        except ValueError:
            soil_encoded = 0
        try:
            crop_encoded = self.fert_crop_le.transform([crop.lower()])[0]
        except ValueError:
            try:
                crop_encoded = self.fert_crop_le.transform([crop])[0]
            except ValueError:
                crop_encoded = 0
                
        scaled_num = self.fert_scaler.transform(pd.DataFrame([{'Temperature': temp, 'Humidity': hum, 'Moisture': moist, 'Nitrogen': n, 'Phosphorus': p, 'Potassium': k}]))[0]
        
        input_df = pd.DataFrame([{
            'Temperature': scaled_num[0], 'Humidity': scaled_num[1], 'Moisture': scaled_num[2],
            'Soil Type': soil_encoded, 'Crop Type': crop_encoded,
            'Nitrogen': scaled_num[3], 'Phosphorus': scaled_num[4], 'Potassium': scaled_num[5]
        }])
        
        input_df = input_df[['Temperature', 'Humidity', 'Moisture', 'Soil Type', 'Crop Type', 'Nitrogen', 'Phosphorus', 'Potassium']]
        
        pred_idx = model.predict(input_df)[0]
        fert = self.fert_label_le.inverse_transform([pred_idx])[0]
        conf = float(np.max(model.predict_proba(input_df)[0])) if hasattr(model, "predict_proba") else None
        return fert, conf

    def predict_yield(self, region, crop, season, year, area, rain, temp, hum, soil, ph, n, p, k, fert, pest, irr, model_name):
        m_key = model_name.lower().replace(" ", "_")
        model = self.yield_models[m_key]
        
        inputs = {}
        for col in ['Region', 'Crop', 'Season', 'Soil_Type', 'Irrigation']:
            val = region if col == 'Region' else crop if col == 'Crop' else season if col == 'Season' else soil if col == 'Soil_Type' else irr
            try:
                inputs[col] = self.yield_encoders[col].transform([val])[0]
            except ValueError:
                inputs[col] = 0
                
        full_inputs = {}
        for col in self.yield_features:
            if col == 'NPK_total':
                full_inputs[col] = n + p + k
            elif col == 'NPK_ratio':
                full_inputs[col] = n / (p + k + 1)
            elif col == 'Temp_Rain_interaction':
                full_inputs[col] = temp * rain / 1000.0
            elif col == 'Fertilizer_per_area':
                full_inputs[col] = fert / area
            elif col == 'Rain_Humidity_index':
                full_inputs[col] = rain * hum / 1000.0
            elif col == 'Rainfall_mm_log':
                full_inputs[col] = np.log1p(rain)
            elif col == 'Area_hectares_log':
                full_inputs[col] = np.log1p(area)
            elif col == 'Fertilizer_kg_per_ha_log':
                full_inputs[col] = np.log1p(fert)
            elif col == 'Pesticide_kg_per_ha_log':
                full_inputs[col] = np.log1p(pest)
            elif col in ['Region', 'Crop', 'Season', 'Soil_Type', 'Irrigation']:
                full_inputs[col] = inputs[col]
            elif col == 'Year':
                full_inputs[col] = year
            elif col == 'Temperature_C':
                full_inputs[col] = temp
            elif col == 'Humidity_pct':
                full_inputs[col] = hum
            elif col == 'Soil_pH':
                full_inputs[col] = ph
            elif col == 'Nitrogen_kg_per_ha':
                full_inputs[col] = n
            elif col == 'Phosphorus_kg_per_ha':
                full_inputs[col] = p
            elif col == 'Potassium_kg_per_ha':
                full_inputs[col] = k
                
        input_df = pd.DataFrame([full_inputs])
        input_df = input_df[self.yield_features]
        scaled = self.yield_scaler.transform(input_df)
        val = max(0.0, float(model.predict(scaled)[0]))
        return val

    def predict_disease(self, crop, part, temp, hum, moist, sym1, sym2, model_name):
        m_key = model_name.lower().replace(" ", "_")
        model = self.disease_models[m_key]
        
        inputs = {}
        for col in ['Crop', 'Affected_Part', 'Symptom_1', 'Symptom_2']:
            val = crop if col == 'Crop' else part if col == 'Affected_Part' else sym1 if col == 'Symptom_1' else sym2
            try:
                inputs[col] = self.disease_encoders[col].transform([val])[0]
            except ValueError:
                inputs[col] = 0
                
        scaled_num = self.disease_scaler.transform(pd.DataFrame([{'Temperature': temp, 'Humidity': hum, 'Soil_Moisture': moist}]))[0]
        
        input_df = pd.DataFrame([{
            'Crop': inputs['Crop'], 'Affected_Part': inputs['Affected_Part'],
            'Temperature': scaled_num[0], 'Humidity': scaled_num[1], 'Soil_Moisture': scaled_num[2],
            'Symptom_1': inputs['Symptom_1'], 'Symptom_2': inputs['Symptom_2']
        }])
        input_df = input_df[['Crop', 'Affected_Part', 'Temperature', 'Humidity', 'Soil_Moisture', 'Symptom_1', 'Symptom_2']]
        pred_idx = model.predict(input_df)[0]
        disease = self.disease_label_le.inverse_transform([pred_idx])[0]
        conf = float(np.max(model.predict_proba(input_df)[0])) if hasattr(model, "predict_proba") else None
        return disease, conf

# Instantiate local model fallback
local_inference = LocalModelInference()
local_loaded = local_inference.load()


# --- CSS STYLING ---
def inject_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@300;400;500;600;700;800&display=swap');

        /* Font rules */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4, h5, .hero-title {
            font-family: 'Outfit', sans-serif !important;
        }

        /* Animated aurora backdrop for the whole app */
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(46, 175, 90, 0.18) 0%, transparent 42%),
                radial-gradient(circle at 88% 15%, rgba(0, 188, 212, 0.14) 0%, transparent 45%),
                radial-gradient(circle at 50% 95%, rgba(255, 152, 0, 0.10) 0%, transparent 40%),
                #0B0F0D;
            background-attachment: fixed;
        }

        /* Make every container transparent so the aurora shows through everywhere,
           and force a light default text color across the whole app */
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stMain"],
        .main, .block-container {
            background: transparent !important;
        }
        [data-testid="stHeader"] { background: rgba(11,15,13,0.0) !important; }

        html, body, .stApp, [data-testid="stAppViewContainer"], .main, .block-container,
        p, span, label, li, div, .stMarkdown, .stText {
            color: #E8F0EA;
        }
        h1, h2, h3, h4, h5, h6 { color: #FFFFFF; }

        /* Hide default streamlit chrome clutter */
        #MainMenu, footer {visibility: hidden;}

        /* ===================== HERO HEADER ===================== */
        .glass-header {
            background: linear-gradient(120deg, #0F3D1F 0%, #1B5E20 38%, #2E7D32 70%, #1B7A4D 100%);
            background-size: 200% 200%;
            animation: heroShift 12s ease infinite;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 26px;
            padding: 3rem 3rem;
            color: #FFFFFF;
            margin-bottom: 2.2rem;
            box-shadow: 0 20px 60px rgba(0, 60, 20, 0.45), inset 0 1px 0 rgba(255,255,255,0.08);
            position: relative;
            overflow: hidden;
        }
        @keyframes heroShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        .glass-header::before {
            content: '';
            position: absolute;
            top: -60%;
            left: -20%;
            width: 70%;
            height: 220%;
            background: radial-gradient(circle, rgba(255,255,255,0.10) 0%, transparent 65%);
            transform: rotate(15deg);
        }
        .glass-header::after {
            content: '🌾';
            position: absolute;
            font-size: 11rem;
            right: -1.5rem;
            bottom: -3.5rem;
            opacity: 0.10;
            transform: rotate(-12deg);
            filter: drop-shadow(0 0 10px rgba(0,0,0,0.4));
        }
        .hero-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
            color: #C8F7DC;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.22);
            padding: 0.35rem 0.9rem;
            border-radius: 50px;
            margin-bottom: 1rem;
            backdrop-filter: blur(6px);
        }
        .header-title {
            font-size: 3.2rem;
            font-weight: 800;
            margin: 0;
            letter-spacing: -1.5px;
            background: linear-gradient(135deg, #FFFFFF 10%, #B9F6CA 60%, #69F0AE 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-shadow: 0 4px 30px rgba(0,0,0,0.15);
            position: relative;
            z-index: 2;
        }
        .header-desc {
            font-size: 1.12rem;
            font-weight: 300;
            opacity: 0.92;
            margin-top: 0.7rem;
            max-width: 680px;
            line-height: 1.55;
            position: relative;
            z-index: 2;
        }
        .hero-stats {
            display: flex;
            gap: 2.2rem;
            margin-top: 1.8rem;
            position: relative;
            z-index: 2;
            flex-wrap: wrap;
        }
        .hero-stat-chip {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.16);
            border-radius: 14px;
            padding: 0.6rem 1.1rem;
            backdrop-filter: blur(8px);
        }
        .hero-stat-chip .num { font-size: 1.25rem; font-weight: 800; color: #E8FFF1; }
        .hero-stat-chip .lbl { font-size: 0.72rem; color: #B9F6CA; text-transform: uppercase; letter-spacing: 1px; }

        /* ===================== INFO / RESULT CARDS ===================== */
        .glass-card {
            background: linear-gradient(160deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.015) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 20px;
            padding: 1.9rem;
            box-shadow: 0 10px 34px rgba(0, 0, 0, 0.28);
            transition: all 0.35s cubic-bezier(0.25, 0.8, 0.25, 1);
            margin-bottom: 1.5rem;
            backdrop-filter: blur(10px);
        }
        .glass-card:hover {
            transform: translateY(-5px);
            border-color: rgba(76, 175, 80, 0.4);
            box-shadow: 0 18px 46px rgba(76, 175, 80, 0.18);
        }
        .result-card {
            position: relative;
            overflow: hidden;
            animation: fadeSlideIn 0.5s ease;
        }
        .result-card::after {
            content: '';
            position: absolute;
            top: 0; right: 0;
            width: 140px; height: 140px;
            background: radial-gradient(circle, rgba(255,255,255,0.10) 0%, transparent 70%);
            border-radius: 50%;
            transform: translate(30%, -30%);
        }
        @keyframes fadeSlideIn {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .metric-title {
            font-size: 0.85rem;
            color: #81C784;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .metric-value {
            font-size: 2.4rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.8px;
        }
        .metric-desc {
            font-size: 0.88rem;
            color: #B0BEC5;
            margin-top: 0.4rem;
        }

        /* Section headings inside cards */
        .card-heading {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 1.05rem;
            color: #E8F5E9;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 1.2rem;
            padding-bottom: 0.7rem;
            border-bottom: 1px solid rgba(255,255,255,0.08);
        }

        /* Section titles (tab headers) */
        .section-title {
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            font-size: 2rem;
            background: linear-gradient(135deg, #FFFFFF 0%, #A5D6A7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.2rem;
        }
        .section-sub {
            color: #90A4AE;
            font-size: 1rem;
            margin-bottom: 1.8rem;
        }

        /* ===================== BUTTONS ===================== */
        div.stButton > button {
            background: linear-gradient(135deg, #2E7D32 0%, #1B5E20 100%) !important;
            color: white !important;
            border: none !important;
            padding: 0.85rem 2rem !important;
            border-radius: 12px !important;
            font-weight: 700 !important;
            letter-spacing: 0.3px;
            transition: all 0.25s ease !important;
            box-shadow: 0 6px 20px rgba(46, 125, 50, 0.35) !important;
            width: 100%;
        }
        div.stButton > button:hover {
            transform: translateY(-3px) scale(1.01) !important;
            box-shadow: 0 12px 30px rgba(46, 125, 50, 0.5) !important;
            background: linear-gradient(135deg, #43A047 0%, #2E7D32 100%) !important;
        }
        div.stButton > button:active { transform: translateY(-1px) scale(0.99) !important; }

        /* ===================== SIDEBAR ===================== */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0C120E 0%, #0A0E0C 100%) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
        .sidebar-logo-wrap {
            text-align: center;
            padding: 1rem 0 0.5rem 0;
        }
        .sidebar-brand {
            text-align: center;
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            font-size: 1.3rem;
            background: linear-gradient(135deg, #A5D6A7 0%, #66BB6A 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 1.2rem;
            letter-spacing: -0.5px;
        }
        .sidebar-section-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: #6B8F71;
            font-weight: 700;
            margin: 1rem 0 0.6rem 0;
        }

        /* Badge styling */
        .badge {
            background: rgba(76, 175, 80, 0.16);
            border: 1px solid rgba(76, 175, 80, 0.35);
            color: #81C784;
            padding: 0.3rem 0.75rem;
            border-radius: 50px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }
        .badge-accent {
            background: rgba(255, 111, 0, 0.16);
            border: 1px solid rgba(255, 111, 0, 0.35);
            color: #FFB300;
            padding: 0.3rem 0.75rem;
            border-radius: 50px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }
        .badge-danger {
            background: rgba(229, 57, 53, 0.14);
            border: 1px solid rgba(229, 57, 53, 0.35);
            color: #EF5350;
            padding: 0.3rem 0.75rem;
            border-radius: 50px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }
        .badge-info {
            background: rgba(0, 188, 212, 0.14);
            border: 1px solid rgba(0, 188, 212, 0.35);
            color: #4DD0E1;
            padding: 0.3rem 0.75rem;
            border-radius: 50px;
            font-size: 0.78rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }

        /* Section Dividers */
        .divider {
            height: 1px;
            background: linear-gradient(90deg, rgba(255,255,255,0.02) 0%, rgba(255,255,255,0.18) 50%, rgba(255,255,255,0.02) 100%);
            margin: 1.2rem 0;
        }
        .nav-wrap { margin-bottom: 1.8rem; }

        /* Sliders */
        div[data-testid="stSlider"] > div > div > div > div { background: linear-gradient(90deg, #2E7D32, #66BB6A) !important; }
        div[data-testid="stSlider"] label, div[data-testid="stSlider"] p { color: #E8F0EA !important; }
        div[data-testid="stTickBar"] { display: none; }
        div[data-testid="stSlider"] div[data-testid="stThumbValue"] { color: #B9F6CA !important; font-weight: 700 !important; }

        /* Selectbox / number input / text input containers */
        div[data-baseweb="select"] > div {
            background: rgba(255,255,255,0.06) !important;
            border-color: rgba(255,255,255,0.15) !important;
            border-radius: 10px !important;
            color: #FFFFFF !important;
        }
        div[data-baseweb="select"] * { color: #FFFFFF !important; }
        /* Dropdown popover list (rendered in a portal, keep readable on its own light/dark surface) */
        ul[data-testid="stSelectboxVirtualDropdown"] { background: #16201A !important; }
        ul[data-testid="stSelectboxVirtualDropdown"] li { color: #E8F0EA !important; }

        input[type="number"], input[type="text"] {
            background: rgba(255,255,255,0.06) !important;
            border-radius: 10px !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            border: 1px solid rgba(255,255,255,0.15) !important;
        }

        /* Number Input widgets (Year of Planting, Total Area, etc.) — targets the
           REAL DOM structure from Streamlit 1.37 source: the outer wrapper is
           data-testid="stNumberInput", the focus/border container is
           data-testid="stNumberInputContainer", and the actual <input> is
           data-testid="stNumberInput-Input". Maximum specificity + !important
           so nothing else can win regardless of theme/cache state. */
        div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"],
        div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"].focused,
        div[data-testid="stNumberInput"] div[data-baseweb="input"] {
            background-color: rgba(255,255,255,0.07) !important;
            border: 1px solid rgba(255,255,255,0.18) !important;
            border-radius: 10px !important;
            box-shadow: none !important;
        }
        div[data-testid="stNumberInput"] div[data-testid="stNumberInputContainer"].focused {
            border: 1px solid #66BB6A !important;
            box-shadow: 0 0 0 1px #66BB6A !important;
        }
        div[data-testid="stNumberInput"] input,
        input[data-testid="stNumberInput-Input"] {
            background-color: transparent !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            font-weight: 700 !important;
            font-size: 15px !important;
            caret-color: #66BB6A !important;
            opacity: 1 !important;
        }
        input[data-testid="stNumberInput-Input"]::placeholder {
            color: #90A4AE !important;
            -webkit-text-fill-color: #90A4AE !important;
            opacity: 1 !important;
        }
        div[data-testid="stNumberInput"] button[data-testid="stNumberInput-StepDown"],
        div[data-testid="stNumberInput"] button[data-testid="stNumberInput-StepUp"] {
            background-color: rgba(255,255,255,0.08) !important;
            border-color: rgba(255,255,255,0.18) !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stNumberInput"] button:hover {
            background-color: rgba(76, 175, 80, 0.25) !important;
        }
        div[data-testid="stNumberInput"] svg { fill: #FFFFFF !important; }

        /* Generic BaseWeb text input wrapper (e.g. any st.text_input elsewhere) */
        div[data-baseweb="input"]:not(div[data-testid="stNumberInput"] div) {
            background: rgba(255,255,255,0.07) !important;
            border: 1px solid rgba(255,255,255,0.18) !important;
        }
        div[data-baseweb="input"]:focus-within {
            border-color: #66BB6A !important;
            box-shadow: 0 0 0 1px #66BB6A !important;
        }

        label, .stSelectbox label, .stNumberInput label, .stSlider label {
            color: #C8E6C9 !important;
            font-weight: 600 !important;
        }

        /* Widget helper/caption text */
        .stMarkdown p, .stCaption, small { color: #B0BEC5 !important; }

        /* st.info / st.warning / st.error / st.success boxes: keep their own text readable */
        div[data-testid="stAlert"] p { color: inherit !important; }

        /* Tables / dataframes */
        .stDataFrame { border-radius: 14px; overflow: hidden; }

        /* Expander styling (Quick Tips) */
        div[data-testid="stExpander"] {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(129, 199, 132, 0.18);
            border-radius: 14px;
            margin-top: 0.9rem;
            overflow: hidden;
            transition: all 0.25s ease;
        }
        div[data-testid="stExpander"]:hover {
            border-color: rgba(129, 199, 132, 0.4);
            box-shadow: 0 6px 18px rgba(76,175,80,0.12);
        }
        div[data-testid="stExpander"] summary {
            font-weight: 600 !important;
            color: #A5D6A7 !important;
        }

        /* Toast styling */
        div[data-testid="stToast"] {
            background: #16201A !important;
            border: 1px solid rgba(129,199,132,0.3) !important;
            color: #E8F0EA !important;
        }

        /* Empty state info card */
        .empty-state {
            border: 1.5px dashed rgba(129, 199, 132, 0.35);
            border-radius: 18px;
            padding: 2.2rem 1.6rem;
            text-align: center;
            background: rgba(76, 175, 80, 0.04);
            color: #90CA92;
        }
        .empty-state .icon { font-size: 2.4rem; margin-bottom: 0.6rem; }
        .empty-state .txt { font-size: 0.95rem; color: #A5C9A8; }
        </style>
    """, unsafe_allow_html=True)

# Run CSS injection
inject_custom_css()

# --- HEADER SECTION ---
st.markdown("""
<div class="glass-header">
    <div class="hero-eyebrow">🌱 Precision Agriculture &nbsp;•&nbsp; ML + Deep Learning</div>
    <div class="header-title">AgriIntellect AI </div>
    <div class="header-desc">An integrated intelligence suite for modern farming — crop selection, fertilizer dosing, yield forecasting, and disease diagnostics, all powered by ensemble machine learning and deep neural networks.</div>
    <div class="hero-stats">
        <div class="hero-stat-chip"><div class="num">4</div><div class="lbl">AI Modules</div></div>
        <div class="hero-stat-chip"><div class="num">4</div><div class="lbl">Model Architectures</div></div>
        <div class="hero-stat-chip"><div class="num">10+</div><div class="lbl">Crops Supported</div></div>
        <div class="hero-stat-chip"><div class="num">20</div><div class="lbl">Pakistani Regions</div></div>
    </div>
</div>
""", unsafe_allow_html=True)


# --- SIDEBAR STATUS ---
with st.sidebar:
    st.markdown("""
        <div class="sidebar-logo-wrap">
            <div style="font-size: 3.2rem; line-height: 1;">🌾</div>
        </div>
        <div class="sidebar-brand">AgriIntellect AI</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">System Configuration</div>', unsafe_allow_html=True)

    # Check server availability
    api_online = False
    try:
        r = requests.get(f"{API_URL.replace('/api/v1', '')}/health", timeout=1.5)
        if r.status_code == 200:
            res = r.json()
            api_online = res.get("status") == "healthy"
    except:
        api_online = False

    # Status indicator
    if api_online:
        st.markdown('<span class="badge">🟢 FastAPI Online</span>', unsafe_allow_html=True)
    elif local_loaded:
        st.markdown('<span class="badge-accent">🟠 API Offline (Local Engine Active)</span>', unsafe_allow_html=True)
    else:
        st.error("⚠️ No Engine Loaded. Run training or API first.")

    st.markdown('<div class="sidebar-section-label">Inference Engine</div>', unsafe_allow_html=True)
    model_sel = st.selectbox(
        "Choose Inference Model",
        ["Random Forest", "XGBoost", "LightGBM", "Deep Learning"],
        help="Select which machine learning architecture to use for predictions.",
        label_visibility="collapsed"
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.info("💡 **Pro Tip:** The Yield Prediction page automatically compares ALL models simultaneously!")

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown("""
        <div style="text-align:center; opacity:0.5; font-size:0.75rem; margin-top: 1rem;">
            Built with 🌿 for smarter farming<br>© 2026 AgriIntellect AI
        </div>
    """, unsafe_allow_html=True)


# --- ROUTING LOGIC FOR CHOSEN TAB ---
st.markdown('<div class="nav-wrap"></div>', unsafe_allow_html=True)
if option_menu:
    selected_tab = option_menu(
        menu_title=None,
        options=["Crop Recommendation", "Fertilizer Helper", "Yield Predictor", "Disease Diagnostics", "Analytics & Training"],
        icons=["flower1", "droplet-half", "graph-up", "shield-slash", "bar-chart-line"],
        menu_icon="cast",
        default_index=0,
        orientation="horizontal",
        styles={
            # NOTE: this component renders inside its own iframe with a plain
            # white page behind it. Every color below must be a fully OPAQUE
            # color (no low-alpha rgba) or the white page shows through.
            "container": {
                "padding": "10px !important",
                "background-color": "#132018",
                "border": "1px solid #1F3327",
                "border-radius": "18px",
                "box-shadow": "0 10px 30px rgba(0,0,0,0.35)",
            },
            "nav": {"background-color": "#132018"},
            "icon": {"color": "#81C784", "font-size": "17px"},
            "nav-link": {
                "font-size": "14.5px",
                "font-weight": "600",
                "text-align": "center",
                "margin": "0px 4px",
                "padding": "12px 10px",
                "border-radius": "12px",
                "background-color": "#132018",
                "color": "#B0BEC5",
                "--hover-color": "#1B3A25",
            },
            "nav-link-selected": {
                "background-color": "#2E7D32",
                "color": "#FFFFFF",
                "font-weight": "700",
                "box-shadow": "0 6px 18px rgba(46,125,50,0.45)",
            },
        }
    )
else:
    # Fallback to standard streamlit tabs
    st_tabs = st.tabs(["Crop Recommendation", "Fertilizer Helper", "Yield Predictor", "Disease Diagnostics", "Analytics & Training"])
    selected_tab = "Crop Recommendation"  # Default mapping below


# =============================================================================
# 1. TAB: CROP RECOMMENDATION
# =============================================================================
def draw_crop_tab():
    st.markdown('<div class="section-title">🌱 Crop Recommendation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Recommend the most suitable crop to grow based on environmental and soil chemistry metrics.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">🧪 Soil &amp; Environmental Inputs</div>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            n = st.slider("Nitrogen (N)", 0, 150, 75, help="Nitrogen content in soil (kg/ha)")
            p = st.slider("Phosphorus (P)", 5, 145, 45, help="Phosphorus content in soil (kg/ha)")
            k = st.slider("Potassium (K)", 5, 205, 40, help="Potassium content in soil (kg/ha)")
        with c2:
            temp = st.slider("Temperature (°C)", 10.0, 45.0, 26.0)
            hum = st.slider("Humidity (%)", 15.0, 100.0, 65.0)
        with c3:
            ph = st.slider("Soil pH", 3.5, 9.5, 6.2, step=0.1)
            rain = st.slider("Rainfall (mm)", 20.0, 300.0, 120.0)
            
        predict_btn = st.button("Recommend Optimal Crop")
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("💡 Quick tips for accurate results"):
            st.markdown("""
            - **Nitrogen (N)** drives leafy green growth — low levels often suit legumes.
            - **Soil pH** near 6.0–7.0 suits most staple crops; extremes favor specialty crops.
            - **Rainfall** above 200mm generally favors rice, while lower rainfall suits millet or cotton.
            """)
        
    with col2:
        # --- LIVE RADAR PREVIEW (updates instantly as sliders move, no button needed) ---
        st.markdown('<div class="glass-card" style="padding: 1.2rem 1.2rem 0.4rem 1.2rem;">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading" style="margin-bottom:0.4rem; border:none; padding-bottom:0;">📡 Live Soil Profile</div>', unsafe_allow_html=True)
        radar_categories = ['Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']
        radar_norm = [
            n / 150 * 100, p / 145 * 100, k / 205 * 100,
            (temp - 10) / 35 * 100, hum, (ph - 3.5) / 6.0 * 100, rain / 300 * 100
        ]
        radar_fig = go.Figure()
        radar_fig.add_trace(go.Scatterpolar(
            r=radar_norm + [radar_norm[0]],
            theta=radar_categories + [radar_categories[0]],
            fill='toself',
            fillcolor='rgba(76, 175, 80, 0.35)',
            line=dict(color='#66BB6A', width=2.5),
            hovertemplate="%{theta}: %{r:.0f}%<extra></extra>"
        ))
        radar_fig.update_layout(
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor='rgba(255,255,255,0.12)'),
                angularaxis=dict(gridcolor='rgba(255,255,255,0.12)', color='#B0BEC5')
            ),
            showlegend=False,
            paper_bgcolor='rgba(0,0,0,0)',
            height=260,
            margin=dict(l=30, r=30, t=20, b=20),
            font=dict(color='#CFD8DC', size=11)
        )
        st.plotly_chart(radar_fig, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

        if predict_btn:
            with st.spinner("Analyzing soil and climate parameters..."):
                crop_res = None
                conf = None
                
                if api_online:
                    try:
                        payload = {"n": n, "p": p, "k": k, "temperature": temp, "humidity": hum, "ph": ph, "rainfall": rain, "model": model_sel}
                        r = requests.post(f"{API_URL}/predict/crop", json=payload)
                        if r.status_code == 200:
                            data = r.json()
                            crop_res = data.get("crop")
                            conf = data.get("confidence")
                    except Exception as e:
                        st.warning(f"API prediction failed: {e}. Falling back to local engine.")
                        
                if crop_res is None and local_loaded:
                    crop_res, conf = local_inference.predict_crop(n, p, k, temp, hum, ph, rain, model_sel)
                    
                if crop_res:
                    st.markdown(f"""
                        <div class="glass-card result-card" style="border-left: 6px solid #4CAF50;">
                            <div class="badge">🌱 CROP RECOMMENDATION</div>
                            <div class="metric-value" style="color: #81C784; margin-top: 0.5rem;">{crop_res.capitalize()}</div>
                            <div class="metric-desc" style="font-size: 1.1rem; margin-top: 0.5rem;">
                                Confidence Score: <b>{f"{conf*100:.1f}%" if conf else "N/A"}</b>
                            </div>
                            <div class="divider" style="margin: 1rem 0;"></div>
                            <p style="font-size: 0.95rem; color: #ECEFF1; line-height: 1.5;">
                                Soil characteristics and environmental inputs align with the optimal growth patterns of <b>{crop_res}</b>. Ensure appropriate irrigation corresponding to the {rain} mm rainfall profile.
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    if conf and conf > 0.75:
                        st.balloons()
                else:
                    st.error("Prediction Engine failed. Please verify that model files exist by checking the Analytics tab.")
        else:
            st.markdown("""
                <div class="empty-state">
                    <div class="icon">🌾</div>
                    <div class="txt">Enter values and click <b>“Recommend Optimal Crop”</b><br>to get your personalized recommendation.</div>
                </div>
            """, unsafe_allow_html=True)


# =============================================================================
# 2. TAB: FERTILIZER HELPER
# =============================================================================
def draw_fert_tab():
    st.markdown('<div class="section-title">💧 Fertilizer Helper</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Identify chemical nutrient deficits in your soil and get tailored fertilizer recommendations.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">🌍 Environmental Conditions &amp; Soil Profile</div>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            soil_type = st.selectbox("Soil Type", SOIL_TYPES)
            crop_type = st.selectbox("Crop Type", CROPS)
        with c2:
            n_soil = st.slider("Soil Nitrogen (N)", 0, 150, 60, help="N content in soil (kg/ha)")
            p_soil = st.slider("Soil Phosphorus (P)", 0, 100, 40, help="P content in soil (kg/ha)")
            k_soil = st.slider("Soil Potassium (K)", 0, 120, 35, help="K content in soil (kg/ha)")
        with c3:
            temp_f = st.slider("Temperature (°C) ", 15.0, 40.0, 28.0)
            hum_f = st.slider("Humidity (%) ", 30.0, 90.0, 60.0)
            moist_f = st.slider("Soil Moisture (%)", 10.0, 80.0, 40.0)
            
        predict_btn = st.button("Calculate Fertilizer Dose")
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("💡 Quick tips for accurate results"):
            st.markdown("""
            - **Low Nitrogen** → Urea is usually recommended for fast green-up.
            - **Balanced NPK deficits** → compound fertilizers like 19-19-19 work well.
            - **High soil moisture** can mask true nutrient deficiencies — measure after a dry spell if possible.
            """)
        
    with col2:
        # --- LIVE NPK GAUGE PREVIEW ---
        st.markdown('<div class="glass-card" style="padding: 1.2rem;">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading" style="margin-bottom:0.8rem; border:none; padding-bottom:0;">⚡ Live Nutrient Balance</div>', unsafe_allow_html=True)
        nutrient_rows = [("N", n_soil, 150, "#66BB6A"), ("P", p_soil, 100, "#4DD0E1"), ("K", k_soil, 120, "#FFB300")]
        for label, val, maxv, color in nutrient_rows:
            pct = min(100, val / maxv * 100)
            st.markdown(f"""
                <div style="margin-bottom: 0.8rem;">
                    <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#B0BEC5; margin-bottom:4px;">
                        <span><b style="color:{color};">{label}</b></span><span>{val} kg/ha</span>
                    </div>
                    <div style="background: rgba(255,255,255,0.08); border-radius: 8px; height: 10px; overflow:hidden;">
                        <div style="width:{pct:.0f}%; background: linear-gradient(90deg, {color}AA, {color}); height:100%; border-radius:8px; transition: width 0.4s ease;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        st.markdown(f"""
            <div style="display:flex; gap:0.5rem; margin-top:0.6rem; flex-wrap:wrap;">
                <span class="badge-info">🌡️ {temp_f:.0f}°C</span>
                <span class="badge-info">💦 {hum_f:.0f}% RH</span>
                <span class="badge-info">🪣 {moist_f:.0f}% Moist</span>
            </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if predict_btn:
            with st.spinner("Computing nutrient deficiencies..."):
                fert_res = None
                conf = None
                
                if api_online:
                    try:
                        payload = {
                            "Temperature": temp_f, "Humidity": hum_f, "Moisture": moist_f,
                            "Soil_Type": soil_type, "Crop_Type": crop_type,
                            "Nitrogen": n_soil, "Phosphorus": p_soil, "Potassium": k_soil,
                            "model": model_sel
                        }
                        r = requests.post(f"{API_URL}/predict/fertilizer", json=payload)
                        if r.status_code == 200:
                            data = r.json()
                            fert_res = data.get("fertilizer")
                            conf = data.get("confidence")
                    except Exception as e:
                        st.warning(f"API prediction failed: {e}. Falling back to local engine.")
                        
                if fert_res is None and local_loaded:
                    fert_res, conf = local_inference.predict_fert(temp_f, hum_f, moist_f, soil_type, crop_type, n_soil, p_soil, k_soil, model_sel)
                    
                if fert_res:
                    # Explanations for recommended fertilizers
                    expl_map = {
                        'Urea': "Highly concentrated nitrogenous fertilizer to address severe Nitrogen deficits and boost green vegetative growth.",
                        'DAP': "Diammonium Phosphate provides balanced doses of Nitrogen and Phosphorus. Ideal for seed germination and root strengthening.",
                        'MOP': "Muriate of Potash provides Potassium to help crops build disease resistance, starch quality, and drought tolerance.",
                        'SSP': "Single Super Phosphate delivers Phosphorus and Sulfur. Enhances plant vigor, oil synthesis (in oilseed crops), and leaf growth.",
                        '10-26-26': "A balanced compound NPK fertilizer with higher Potassium/Phosphorus portions, ideal for root crops or late stages.",
                        '20-20-0': "NP fertilizer supplying nitrogen and phosphate. Ideal for early growth phases where potassium is sufficient in soil.",
                        '19-19-19': "Broad-spectrum balanced NPK fertilizer providing equal nourishment for generalized soil deficiency correction.",
                        'None': "Soil chemistry is perfectly balanced! No additional fertilizer inputs required."
                    }
                    st.markdown(f"""
                        <div class="glass-card result-card" style="border-left: 6px solid #FF9800;">
                            <div class="badge-accent">💧 FERTILIZER DECISION</div>
                            <div class="metric-value" style="color: #FFB300; margin-top: 0.5rem;">{fert_res}</div>
                            <div class="metric-desc" style="font-size: 1.1rem; margin-top: 0.5rem;">
                                Confidence Score: <b>{f"{conf*100:.1f}%" if conf else "N/A"}</b>
                            </div>
                            <div class="divider" style="margin: 1rem 0;"></div>
                            <p style="font-size: 0.95rem; color: #ECEFF1; line-height: 1.5;">
                                <b>Description:</b> {expl_map.get(fert_res, "Tailored compound recommendation based on soil nutrient ratios.")}
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    st.toast(f"Recommended: {fert_res}", icon="💧")
                else:
                    st.error("Prediction Engine failed. Please verify that model files exist.")
        else:
            st.markdown("""
                <div class="empty-state">
                    <div class="icon">💧</div>
                    <div class="txt">Enter values and click <b>“Calculate Fertilizer Dose”</b><br>to see your tailored recommendation.</div>
                </div>
            """, unsafe_allow_html=True)


# =============================================================================
# 3. TAB: CROP YIELD PREDICTOR (WITH MULTI-MODEL COMPARISON)
# =============================================================================
def draw_yield_tab():
    st.markdown('<div class="section-title">📈 Crop Yield Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Estimate crop production outputs (tons per hectare) and compare predictions across multiple ML models simultaneously.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">🚜 Detailed Production Inputs</div>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            region = st.selectbox("State/Region", REGIONS)
            crop = st.selectbox("Crop To Predict", CROPS)
            season = st.selectbox("Season", SEASONS)
            year = st.number_input("Year of Planting", 2000, 2030, 2026)
            area = st.number_input("Total Area (Hectares)", 1.0, 100000.0, 250.0, step=10.0)
        with c2:
            rain = st.slider("Annual Rainfall (mm)", 50.0, 3000.0, 950.0)
            temp = st.slider("Average Temp (°C)", 10.0, 45.0, 26.5)
            hum = st.slider("Average Humidity (%)", 15.0, 100.0, 65.0)
            soil = st.selectbox("Soil Type ", SOIL_TYPES)
            soil_ph = st.slider("Soil pH ", 4.0, 9.0, 6.5, step=0.1)
        with c3:
            n = st.slider("N Fertilizer (kg/ha)", 0.0, 200.0, 90.0)
            p = st.slider("P Fertilizer (kg/ha)", 0.0, 120.0, 45.0)
            k = st.slider("K Fertilizer (kg/ha)", 0.0, 150.0, 50.0)
            tot_fert = st.slider("Total Fertilizer Applied (kg/ha)", 0.0, 600.0, 185.0)
            pest = st.slider("Total Pesticide Applied (kg/ha)", 0.0, 100.0, 12.0)
            irr = st.selectbox("Irrigation Active?", ["Yes", "No"])
            
        predict_btn = st.button("Compare Multi-Model Yield Predictions")
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("💡 Quick tips for accurate results"):
            st.markdown("""
            - **Irrigation** typically boosts yield stability more than raw fertilizer volume.
            - Compare all four model architectures — large disagreement between them signals uncertain conditions.
            - **NPK ratio** matters more than total quantity for most staple crops.
            """)
        
    with col2:
        # --- LIVE INPUT SUMMARY (updates instantly) ---
        st.markdown('<div class="glass-card" style="padding: 1.2rem;">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading" style="margin-bottom:0.6rem; border:none; padding-bottom:0;">🧾 Live Input Summary</div>', unsafe_allow_html=True)
        st.markdown(f"""
            <div style="display:flex; flex-wrap:wrap; gap:0.5rem;">
                <span class="badge-info">📍 {region}</span>
                <span class="badge-info">🌾 {crop}</span>
                <span class="badge-info">🗓️ {season}</span>
                <span class="badge">💧 {rain:.0f}mm rain</span>
                <span class="badge">🌡️ {temp:.1f}°C</span>
                <span class="badge-accent">🧪 NPK {n:.0f}-{p:.0f}-{k:.0f}</span>
                <span class="badge-accent">🚿 {irr} Irrigation</span>
            </div>
            <div class="metric-desc" style="margin-top:0.9rem;">Total nutrients applied: <b style="color:#B9F6CA;">{(n+p+k):.0f} kg/ha</b> across <b style="color:#B9F6CA;">{area:,.0f} ha</b></div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if predict_btn:
            with st.spinner("Querying all model predictors..."):
                results = {}
                models_list = ["Random Forest", "XGBoost", "LightGBM", "Deep Learning"]
                
                # Fetch predictions from all models
                for m in models_list:
                    val = None
                    if api_online:
                        try:
                            payload = {
                                "Region": region, "Crop": crop, "Season": season, "Year": year,
                                "Area_hectares": area, "Rainfall_mm": rain, "Temperature_C": temp,
                                "Humidity_pct": hum, "Soil_Type": soil, "Soil_pH": soil_ph,
                                "Nitrogen_kg_per_ha": n, "Phosphorus_kg_per_ha": p, "Potassium_kg_per_ha": k,
                                "Fertilizer_kg_per_ha": tot_fert, "Pesticide_kg_per_ha": pest,
                                "Irrigation": irr, "model": m
                            }
                            r = requests.post(f"{API_URL}/predict/yield", json=payload)
                            if r.status_code == 200:
                                val = r.json().get("predicted_yield_tons_per_ha")
                        except Exception as e:
                            logger.error(f"API predict failed: {e}")
                            
                    if val is None and local_loaded:
                        val = local_inference.predict_yield(
                            region, crop, season, year, area, rain, temp, hum, soil, soil_ph, n, p, k, tot_fert, pest, irr, m
                        )
                        
                    if val is not None:
                        results[m] = val
                        
                if results:
                    st.markdown("##### Model Comparison Results")
                    
                    # Highlight the chosen model prediction
                    chosen_val = results.get(model_sel, list(results.values())[0])
                    tot_production = chosen_val * area
                    
                    st.markdown(f"""
                        <div class="glass-card result-card" style="border-left: 6px solid #00BCD4; padding: 1.2rem; margin-bottom: 1rem;">
                            <div class="badge-info" style="display:inline-flex;">📈 CHOSEN MODEL PREDICTION ({model_sel.upper()})</div>
                            <div class="metric-value" style="color: #00E5FF; font-size: 1.8rem; margin-top: 0.2rem;">{chosen_val:.3f} tons/ha</div>
                            <div style="font-size: 0.9rem; color: #E0F7FA; margin-top: 0.3rem;">
                                Estimated Production: <b>{tot_production:,.2f} tons</b> over {area} ha.
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Plot comparative bar chart
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=list(results.keys()),
                        y=list(results.values()),
                        marker_color=['#1B5E20' if m == model_sel else '#0077C2' for m in results.keys()],
                        text=[f"{v:.2f} t/ha" for v in results.values()],
                        textposition='auto',
                    ))
                    fig.update_layout(
                        title="Yield Prediction Comparison by Model Architecture",
                        xaxis_title="Model Type",
                        yaxis_title="Predicted Yield (tons/ha)",
                        template="plotly_dark",
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        height=280,
                        margin=dict(l=20, r=20, t=50, b=20)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.toast(f"Yield estimated at {chosen_val:.2f} tons/ha", icon="📈")
                    
                else:
                    st.error("Could not fetch predictions. Please ensure models are trained.")
        else:
            st.markdown("""
                <div class="empty-state">
                    <div class="icon">📊</div>
                    <div class="txt">Enter farm data parameters and click <b>“Compare Multi-Model Yield Predictions”</b><br>to compare output estimates.</div>
                </div>
            """, unsafe_allow_html=True)


# =============================================================================
# 4. TAB: CROP DISEASE DIAGNOSTICS
# =============================================================================
def draw_disease_tab():
    st.markdown('<div class="section-title">🛡️ Crop Disease Diagnostics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Diagnose plant pathology issues based on visible symptoms and ambient conditions to obtain remediation advice.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">🔬 Symptom &amp; Climate Check</div>', unsafe_allow_html=True)
        
        c1, c2, c3 = st.columns(3)
        with c1:
            crop = st.selectbox("Crop Affected", CROPS)
            part = st.selectbox("Affected Plant Part", PLANT_PARTS)
        with c2:
            sym1 = st.selectbox("Primary Symptom", SYMPTOMS_1)
            sym2 = st.selectbox("Secondary Symptom", SYMPTOMS_2)
        with c3:
            temp = st.slider("Ambient Temp (°C) ", 10.0, 45.0, 24.0)
            hum = st.slider("Ambient Humidity (%) ", 15.0, 100.0, 80.0)
            moist = st.slider("Soil Moisture (%) ", 5.0, 100.0, 60.0)
            
        predict_btn = st.button("Diagnose Crop Health")
        st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("💡 Quick tips for accurate results"):
            st.markdown("""
            - **High humidity + high soil moisture** is the classic combo for fungal disease risk.
            - Selecting **two symptoms** rather than one greatly improves diagnostic accuracy.
            - Isolate affected plants promptly once a disease is confirmed to limit spread.
            """)
        
    with col2:
        # --- LIVE RISK INDICATOR (heuristic, updates instantly with sliders/symptoms) ---
        risk_score = min(100, max(0,
            (hum - 50) * 0.9 + (moist - 40) * 0.6 +
            (25 if sym1 != 'None' else 0) + (25 if sym2 != 'None' else 0)
        ))
        if risk_score < 30:
            risk_label, risk_color = "Low Risk", "#4CAF50"
        elif risk_score < 65:
            risk_label, risk_color = "Moderate Risk", "#FFB300"
        else:
            risk_label, risk_color = "High Risk", "#E53935"

        st.markdown('<div class="glass-card" style="padding: 1.2rem;">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading" style="margin-bottom:0.6rem; border:none; padding-bottom:0;">⚠️ Live Risk Indicator</div>', unsafe_allow_html=True)
        st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                <span style="font-weight:700; color:{risk_color};">{risk_label}</span>
                <span style="font-size:0.85rem; color:#B0BEC5;">{risk_score:.0f}/100</span>
            </div>
            <div style="background: rgba(255,255,255,0.08); border-radius: 10px; height: 12px; overflow:hidden;">
                <div style="width:{risk_score:.0f}%; background: linear-gradient(90deg, #4CAF50, #FFB300, #E53935); height:100%; border-radius:10px; transition: width 0.4s ease;"></div>
            </div>
            <div style="display:flex; gap:0.5rem; margin-top:0.8rem; flex-wrap:wrap;">
                <span class="badge-info">💦 {hum:.0f}% RH</span>
                <span class="badge-info">🪣 {moist:.0f}% Moist</span>
                <span class="badge-accent">🔎 {sym1} / {sym2}</span>
            </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if predict_btn:
            with st.spinner("Analyzing plant symptoms..."):
                disease_res = None
                conf = None
                treatment = None
                
                if api_online:
                    try:
                        payload = {
                            "Crop": crop, "Affected_Part": part,
                            "Temperature": temp, "Humidity": hum, "Soil_Moisture": moist,
                            "Symptom_1": sym1, "Symptom_2": sym2,
                            "model": model_sel
                        }
                        r = requests.post(f"{API_URL}/predict/disease", json=payload)
                        if r.status_code == 200:
                            data = r.json()
                            disease_res = data.get("disease")
                            conf = data.get("confidence")
                            treatment = data.get("treatment_recommendation")
                    except Exception as e:
                        st.warning(f"API prediction failed: {e}. Falling back to local engine.")
                        
                if disease_res is None and local_loaded:
                    disease_res, conf = local_inference.predict_disease(crop, part, temp, hum, moist, sym1, sym2, model_sel)
                    treatment_map = {
                        'Healthy': "No disease detected. Keep monitoring crop health and maintaining normal watering schedules.",
                        'Rust': "Apply fungicide containing copper or sulfur. Destroy infected plant parts and avoid overhead watering.",
                        'Blight': "Spray contact or systemic fungicide. Clear debris around base and ensure crop rotation next season.",
                        'Powdery Mildew': "Apply potassium bicarbonate, neem oil, or horticultural oil. Prune to improve air circulation.",
                        'Mosaic Virus': "No cure exists for viral diseases. Remove and destroy infected plants immediately to prevent transmission. Control insect vectors (aphids/whiteflies).",
                        'Leaf Spot': "Remove affected leaves. Apply fungicide and ensure adequate spacing between plants to reduce humidity.",
                        'Root Rot': "Reduce soil moisture. Improve drainage. Apply fungicide drench if severe; remove severely collapsed plants."
                    }
                    treatment = treatment_map.get(disease_res)
                    
                if disease_res:
                    badge_color = "#4CAF50" if disease_res == "Healthy" else "#E53935"
                    diag_badge_style = "background: rgba(76,175,80,0.15); border-color: rgba(76,175,80,0.35); color: #81C784;" if disease_res == "Healthy" else "background: rgba(229,57,53,0.14); border-color: rgba(229,57,53,0.35); color: #EF5350;"
                    st.markdown(f"""
                        <div class="glass-card result-card" style="border-left: 6px solid {badge_color};">
                            <div class="badge" style="{diag_badge_style}">🩺 DIAGNOSTIC REPORT</div>
                            <div class="metric-value" style="color: {badge_color}; margin-top: 0.5rem;">{disease_res}</div>
                            <div class="metric-desc" style="font-size: 1.1rem; margin-top: 0.5rem;">
                                Confidence Score: <b>{f"{conf*100:.1f}%" if conf else "N/A"}</b>
                            </div>
                            <div class="divider" style="margin: 1rem 0;"></div>
                            <p style="font-size: 0.95rem; color: #ECEFF1; line-height: 1.5;">
                                <b>Actionable Treatment Recommendation:</b><br>{treatment}
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    if disease_res == "Healthy":
                        st.toast("Your crop looks healthy! 🌿", icon="✅")
                    else:
                        st.toast(f"Detected: {disease_res}", icon="⚠️")
                else:
                    st.error("Prediction Engine failed. Please verify that model files exist.")
        else:
            st.markdown("""
                <div class="empty-state">
                    <div class="icon">🩺</div>
                    <div class="txt">Select symptoms and click <b>“Diagnose Crop Health”</b><br>to view a full diagnostic report.</div>
                </div>
            """, unsafe_allow_html=True)


# =============================================================================
# 5. TAB: ANALYTICS & TRAINING MONITORING
# =============================================================================
def draw_analytics_tab():
    st.markdown('<div class="section-title">📊 Model Analytics &amp; Administrative Control</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Monitor performance accuracies and trigger retraining loops for models.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">🏆 Global Model Accuracy Metrics</div>', unsafe_allow_html=True)
        
        # Load metrics report
        metrics = {}
        if api_online:
            try:
                r = requests.get(f"{API_URL}/metrics")
                if r.status_code == 200:
                    metrics = r.json()
            except Exception as e:
                logger.error(f"Failed to fetch metrics: {e}")
                
        if not metrics and local_loaded:
            metrics = local_inference.metrics
            
        if metrics:
            module_select = st.selectbox(
                "Select Module to View Model Performance Details",
                list(metrics.keys())
            )
            
            module_data = metrics[module_select]
            models = list(module_data.keys())
            
            # Identify metric names
            metric_names = list(module_data[models[0]].keys())
            
            # Plot metrics
            fig = go.Figure()
            for metric in metric_names:
                values = [module_data[m][metric] for m in models]
                fig.add_trace(go.Bar(
                    x=models,
                    y=values,
                    name=metric,
                    text=[f"{v:.4f}" for v in values],
                    textposition='auto'
                ))
                
            fig.update_layout(
                title=f"Performance Comparison for {module_select}",
                xaxis_title="Model Architecture",
                yaxis_title="Metric Score",
                barmode='group',
                template="plotly_dark",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No metrics found. Please trigger model retraining on the right panel to generate them.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-heading">⚙️ Model Retraining &amp; Admin Panel</div>', unsafe_allow_html=True)
        st.write("Triggering this process launches asynchronous model retraining utilizing the generated datasets.")
        
        train_btn = st.button("Trigger Full Pipeline Retraining")
        
        if train_btn:
            retrain_status = False
            if api_online:
                try:
                    r = requests.post(f"{API_URL}/train")
                    if r.status_code == 200:
                        st.success("✅ Training initiated in background successfully! Check the backend console for output log details.")
                        retrain_status = True
                except Exception as e:
                    st.warning(f"FastAPI background training request failed: {e}. Attempting local retraining...")
                    
            if not retrain_status:
                with st.spinner("Running training script locally... This will take a moment."):
                    # Import and run train.py directly inside streamlit thread
                    try:
                        import train
                        train.main()
                        st.success("✅ Models retrained locally successfully! Refreshing components.")
                        # Reload local engine
                        local_inference.load()
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Local training execution failed: {ex}")
                        
        st.write("---")
        st.markdown("##### System Artifacts Path Info")
        st.markdown(f"""
            - **Workspace Directory:** `{os.getcwd()}`
            - **Datasets Folder:** `dataset/`
            - **Model Checkpoints:** `models/`
            - **FastAPI Endpoint:** `http://127.0.0.1:8000`
        """)
        st.markdown('</div>', unsafe_allow_html=True)


# Render Tab Content based on Navigation Menu selection
if option_menu:
    tab_name = selected_tab
else:
    tab_name = selected_tab

if tab_name == "Crop Recommendation":
    draw_crop_tab()
elif tab_name == "Fertilizer Helper":
    draw_fert_tab()
elif tab_name == "Yield Predictor":
    draw_yield_tab()
elif tab_name == "Disease Diagnostics":
    draw_disease_tab()
elif tab_name == "Analytics & Training":
    draw_analytics_tab()
