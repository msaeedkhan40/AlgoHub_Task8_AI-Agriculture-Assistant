"""
AI Agriculture Assistant - FastAPI Backend API
==============================================
Exposes endpoints for prediction, retraining, and metrics.
"""

import os
import time
import json
import logging
import subprocess
from typing import Dict, Any, List, Optional
import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("api")

MODELS_DIR = "models"
START_TIME = time.time()

app = FastAPI(
    title="AI Agriculture Assistant API",
    description="Unified API backend for Crop, Fertilizer, Yield, and Disease predictions.",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State to cache loaded models/scalers/encoders
class ModelState:
    def __init__(self):
        self.models: Dict[str, Dict[str, Any]] = {
            'crop': {},
            'fert': {},
            'yield': {},
            'disease': {}
        }
        self.scalers: Dict[str, Any] = {}
        self.encoders: Dict[str, Any] = {}
        self.yield_features: List[str] = []
        self.metrics: Dict[str, Any] = {}
        self.is_loaded = False

    def load_all_artifacts(self):
        try:
            logger.info("Loading ML models and preprocessors...")
            
            # 1. Crop Recommendation
            self.scalers['crop'] = joblib.load(os.path.join(MODELS_DIR, "crop_scaler.pkl"))
            self.encoders['crop'] = joblib.load(os.path.join(MODELS_DIR, "crop_label_encoder.pkl"))
            for m in ['random_forest', 'xgboost', 'lightgbm', 'deep_learning']:
                self.models['crop'][m] = joblib.load(os.path.join(MODELS_DIR, f"crop_{m}.pkl"))

            # 2. Fertilizer Recommendation
            self.scalers['fert'] = joblib.load(os.path.join(MODELS_DIR, "fert_scaler.pkl"))
            self.encoders['fert_soil'] = joblib.load(os.path.join(MODELS_DIR, "fert_soil_encoder.pkl"))
            self.encoders['fert_crop'] = joblib.load(os.path.join(MODELS_DIR, "fert_crop_encoder.pkl"))
            self.encoders['fert_label'] = joblib.load(os.path.join(MODELS_DIR, "fert_label_encoder.pkl"))
            for m in ['random_forest', 'xgboost', 'lightgbm', 'deep_learning']:
                self.models['fert'][m] = joblib.load(os.path.join(MODELS_DIR, f"fert_{m}.pkl"))

            # 3. Crop Yield Prediction
            self.scalers['yield'] = joblib.load(os.path.join(MODELS_DIR, "yield_scaler.pkl"))
            self.encoders['yield_encoders'] = joblib.load(os.path.join(MODELS_DIR, "yield_encoders.pkl"))
            self.yield_features = joblib.load(os.path.join(MODELS_DIR, "yield_features.pkl"))
            for m in ['random_forest', 'xgboost', 'lightgbm', 'deep_learning']:
                self.models['yield'][m] = joblib.load(os.path.join(MODELS_DIR, f"yield_{m}.pkl"))

            # 4. Crop Disease Prediction
            self.scalers['disease'] = joblib.load(os.path.join(MODELS_DIR, "disease_scaler.pkl"))
            self.encoders['disease_encoders'] = joblib.load(os.path.join(MODELS_DIR, "disease_encoders.pkl"))
            self.encoders['disease_label'] = joblib.load(os.path.join(MODELS_DIR, "disease_label_encoder.pkl"))
            for m in ['random_forest', 'xgboost', 'lightgbm', 'deep_learning']:
                self.models['disease'][m] = joblib.load(os.path.join(MODELS_DIR, f"disease_{m}.pkl"))

            # Load metrics report
            metrics_path = os.path.join(MODELS_DIR, "model_metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path, 'r') as f:
                    self.metrics = json.load(f)
            else:
                self.metrics = {}

            self.is_loaded = True
            logger.info("All ML models and preprocessors loaded successfully!")
        except Exception as e:
            logger.error(f"Error loading models: {e}", exc_info=True)
            self.is_loaded = False

state = ModelState()

@app.on_event("startup")
def startup_event():
    state.load_all_artifacts()

# Custom helper to map model selection standard names
def map_model_name(sel: str) -> str:
    mapping = {
        'Random Forest': 'random_forest',
        'XGBoost': 'xgboost',
        'LightGBM': 'lightgbm',
        'Deep Learning': 'deep_learning'
    }
    return mapping.get(sel, 'random_forest')


# =============================================================================
# PYDANTIC SCHEMAS
# =============================================================================
class CropRequest(BaseModel):
    n: float = Field(..., description="Nitrogen level in soil", example=50)
    p: float = Field(..., description="Phosphorus level in soil", example=40)
    k: float = Field(..., description="Potassium level in soil", example=35)
    temperature: float = Field(..., description="Temperature in C", example=25.0)
    humidity: float = Field(..., description="Relative humidity in %", example=70.0)
    ph: float = Field(..., description="Soil pH value", example=6.5)
    rainfall: float = Field(..., description="Rainfall in mm", example=100.0)
    model: str = Field("Random Forest", description="Model: Random Forest, XGBoost, LightGBM, Deep Learning")

class FertilizerRequest(BaseModel):
    Temperature: float = Field(..., example=27.0)
    Humidity: float = Field(..., example=60.0)
    Moisture: float = Field(..., example=45.0)
    Soil_Type: str = Field(..., example="Alluvial")
    Crop_Type: str = Field(..., example="Rice")
    Nitrogen: float = Field(..., example=40)
    Phosphorus: float = Field(..., example=30)
    Potassium: float = Field(..., example=25)
    model: str = Field("Random Forest")

class YieldRequest(BaseModel):
    Region: str = Field(..., example="Punjab")
    Crop: str = Field(..., example="Wheat")
    Season: str = Field(..., example="Rabi")
    Year: int = Field(..., example=2024)
    Area_hectares: float = Field(..., example=120.0)
    Rainfall_mm: float = Field(..., example=650.0)
    Temperature_C: float = Field(..., example=22.0)
    Humidity_pct: float = Field(..., example=55.0)
    Soil_Type: str = Field(..., example="Alluvial")
    Soil_pH: float = Field(..., example=6.8)
    Nitrogen_kg_per_ha: float = Field(..., example=90.0)
    Phosphorus_kg_per_ha: float = Field(..., example=45.0)
    Potassium_kg_per_ha: float = Field(..., example=40.0)
    Fertilizer_kg_per_ha: float = Field(..., example=180.0)
    Pesticide_kg_per_ha: float = Field(..., example=3.5)
    Irrigation: str = Field(..., example="Yes")
    model: str = Field("Random Forest")

class DiseaseRequest(BaseModel):
    Crop: str = Field(..., example="Rice")
    Affected_Part: str = Field(..., example="Leaves")
    Temperature: float = Field(..., example=24.0)
    Humidity: float = Field(..., example=85.0)
    Soil_Moisture: float = Field(..., example=65.0)
    Symptom_1: str = Field(..., example="Spots")
    Symptom_2: str = Field(..., example="Rust")
    model: str = Field("Random Forest")


# =============================================================================
# API ROUTES
# =============================================================================
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "uptime_seconds": round(time.time() - START_TIME, 2),
        "models_loaded": state.is_loaded
    }

@app.get("/api/v1/metrics")
def get_metrics():
    if not state.is_loaded or not state.metrics:
        # Try loading again
        state.load_all_artifacts()
    return state.metrics

def run_training_in_background():
    try:
        logger.info("Retraining triggered in background...")
        # Run train.py synchronously as a subprocess
        result = subprocess.run(["python", "train.py"], capture_output=True, text=True, check=True)
        logger.info(f"Retraining output: {result.stdout}")
        state.load_all_artifacts()
    except Exception as e:
        logger.error(f"Retraining error: {e}", exc_info=True)

@app.post("/api/v1/train")
def trigger_train(background_tasks: BackgroundTasks):
    background_tasks.add_task(run_training_in_background)
    return {"message": "Model training pipeline started in the background."}


@app.post("/api/v1/predict/crop")
def predict_crop(req: CropRequest):
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")
        
    model_key = map_model_name(req.model)
    model = state.models['crop'].get(model_key)
    scaler = state.scalers['crop']
    le = state.encoders['crop']
    
    if not model:
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is not available.")
        
    try:
        # Shape input
        input_data = pd.DataFrame([{
            'n': req.n,
            'p': req.p,
            'k': req.k,
            'temperature': req.temperature,
            'humidity': req.humidity,
            'ph': req.ph,
            'rainfall': req.rainfall
        }])
        
        # Scale features
        scaled_input = scaler.transform(input_data)
        
        # Predict class index
        pred_idx = model.predict(scaled_input)[0]
        
        # Decode back to label name
        crop_name = str(le.inverse_transform([pred_idx])[0])
        
        # Get probability if available
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(scaled_input)[0]
            confidence = float(np.max(probs))
            
        return {
            "crop": crop_name,
            "confidence": confidence,
            "model_used": req.model
        }
    except Exception as e:
        logger.error(f"Crop prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/fertilizer")
def predict_fertilizer(req: FertilizerRequest):
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")
        
    model_key = map_model_name(req.model)
    model = state.models['fert'].get(model_key)
    scaler = state.scalers['fert']
    soil_le = state.encoders['fert_soil']
    crop_le = state.encoders['fert_crop']
    label_le = state.encoders['fert_label']
    
    if not model:
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is not available.")
        
    try:
        # Preprocessing Soil and Crop types
        # Map values safely, using fallback/unseen handling if string is new
        try:
            soil_encoded = soil_le.transform([req.Soil_Type])[0]
        except ValueError:
            # Fallback to class 0 if soil type is unknown
            soil_encoded = 0
            
        try:
            crop_encoded = crop_le.transform([req.Crop_Type.lower()])[0]
        except ValueError:
            try:
                crop_encoded = crop_le.transform([req.Crop_Type])[0]
            except ValueError:
                crop_encoded = 0
                
        # Scale numeric features
        numeric_input = pd.DataFrame([{
            'Temperature': req.Temperature,
            'Humidity': req.Humidity,
            'Moisture': req.Moisture,
            'Nitrogen': req.Nitrogen,
            'Phosphorus': req.Phosphorus,
            'Potassium': req.Potassium
        }])
        
        scaled_numeric = scaler.transform(numeric_input)[0]
        
        # Combine input features matching training column order:
        # Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Phosphorus, Potassium
        # Note: the scaler expects the 6 numeric columns in training order
        features_dict = {
            'Temperature': scaled_numeric[0],
            'Humidity': scaled_numeric[1],
            'Moisture': scaled_numeric[2],
            'Soil Type': soil_encoded,
            'Crop Type': crop_encoded,
            'Nitrogen': scaled_numeric[3],
            'Phosphorus': scaled_numeric[4],
            'Potassium': scaled_numeric[5]
        }
        
        input_df = pd.DataFrame([features_dict])
        
        # Order columns as: Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Phosphorus, Potassium
        input_df = input_df[['Temperature', 'Humidity', 'Moisture', 'Soil Type', 'Crop Type', 'Nitrogen', 'Phosphorus', 'Potassium']]
        
        # Predict class index
        pred_idx = model.predict(input_df)[0]
        
        # Decode back to label name
        fert_name = str(label_le.inverse_transform([pred_idx])[0])
        
        # Get probability if available
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            confidence = float(np.max(probs))
            
        return {
            "fertilizer": fert_name,
            "confidence": confidence,
            "model_used": req.model
        }
    except Exception as e:
        logger.error(f"Fertilizer prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/yield")
def predict_yield(req: YieldRequest):
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")
        
    model_key = map_model_name(req.model)
    model = state.models['yield'].get(model_key)
    scaler = state.scalers['yield']
    encoders = state.encoders['yield_encoders']
    
    if not model:
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is not available.")
        
    try:
        # Start constructing features
        inputs = {}
        
        # Encoders map
        cat_cols = ['Region', 'Crop', 'Season', 'Soil_Type', 'Irrigation']
        for col in cat_cols:
            val = getattr(req, col)
            le = encoders[col]
            try:
                inputs[col] = le.transform([val])[0]
            except ValueError:
                inputs[col] = 0
                
        # Year
        inputs['Year'] = req.Year
        
        # Numeric values to be scaled
        num_dict = {
            'Area_hectares': req.Area_hectares,
            'Rainfall_mm': req.Rainfall_mm,
            'Temperature_C': req.Temperature_C,
            'Humidity_pct': req.Humidity_pct,
            'Soil_pH': req.Soil_pH,
            'Nitrogen_kg_per_ha': req.Nitrogen_kg_per_ha,
            'Phosphorus_kg_per_ha': req.Phosphorus_kg_per_ha,
            'Potassium_kg_per_ha': req.Potassium_kg_per_ha,
            'Fertilizer_kg_per_ha': req.Fertilizer_kg_per_ha,
            'Pesticide_kg_per_ha': req.Pesticide_kg_per_ha
        }
        
        # Scale numeric features
        # Standard scaler expects all features (including categorical features as float) or just the numeric ones?
        # In train.py: scaler was fitted on the entire dataframe of both numerical and label-encoded categorical values!
        # Let's align exactly with train.py scaling logic:
        # scaler = StandardScaler()
        # X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_names)
        # So we must create a full DataFrame of all features in the correct order, and then scale the whole thing!
        
        # Combine all features in their original order
        full_inputs = {}
        # We need to construct the features in exact training order:
        # self.yield_features list contains the training columns order.
        
        for col in state.yield_features:
            # Check interaction features first
            if col == 'NPK_total':
                full_inputs[col] = req.Nitrogen_kg_per_ha + req.Phosphorus_kg_per_ha + req.Potassium_kg_per_ha
            elif col == 'NPK_ratio':
                full_inputs[col] = req.Nitrogen_kg_per_ha / (req.Phosphorus_kg_per_ha + req.Potassium_kg_per_ha + 1)
            elif col == 'Temp_Rain_interaction':
                full_inputs[col] = req.Temperature_C * req.Rainfall_mm / 1000.0
            elif col == 'Fertilizer_per_area':
                full_inputs[col] = req.Fertilizer_kg_per_ha / req.Area_hectares
            elif col == 'Rain_Humidity_index':
                full_inputs[col] = req.Rainfall_mm * req.Humidity_pct / 1000.0
            # Check log-transformed columns
            elif col == 'Rainfall_mm_log':
                full_inputs[col] = np.log1p(req.Rainfall_mm)
            elif col == 'Area_hectares_log':
                full_inputs[col] = np.log1p(req.Area_hectares)
            elif col == 'Fertilizer_kg_per_ha_log':
                full_inputs[col] = np.log1p(req.Fertilizer_kg_per_ha)
            elif col == 'Pesticide_kg_per_ha_log':
                full_inputs[col] = np.log1p(req.Pesticide_kg_per_ha)
            # Check basic categories
            elif col in cat_cols:
                full_inputs[col] = inputs[col]
            # Check other features
            else:
                full_inputs[col] = getattr(req, col)
                
        input_df = pd.DataFrame([full_inputs])
        input_df = input_df[state.yield_features]
        
        # Scale
        scaled_input = scaler.transform(input_df)
        
        # Predict yield
        predicted_yield = float(model.predict(scaled_input)[0])
        
        return {
            "predicted_yield_tons_per_ha": max(0.0, round(predicted_yield, 3)),
            "predicted_production_tons": max(0.0, round(predicted_yield * req.Area_hectares, 2)),
            "model_used": req.model
        }
    except Exception as e:
        logger.error(f"Yield prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/disease")
def predict_disease(req: DiseaseRequest):
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models are not loaded on server.")
        
    model_key = map_model_name(req.model)
    model = state.models['disease'].get(model_key)
    scaler = state.scalers['disease']
    encoders = state.encoders['disease_encoders']
    label_le = state.encoders['disease_label']
    
    if not model:
        raise HTTPException(status_code=400, detail=f"Model '{req.model}' is not available.")
        
    try:
        # Map categoricals: Crop, Affected_Part, Symptom_1, Symptom_2
        cat_cols = ['Crop', 'Affected_Part', 'Symptom_1', 'Symptom_2']
        inputs = {}
        for col in cat_cols:
            val = getattr(req, col)
            le = encoders[col]
            try:
                inputs[col] = le.transform([val])[0]
            except ValueError:
                inputs[col] = 0
                
        # Scale numericals
        numeric_input = pd.DataFrame([{
            'Temperature': req.Temperature,
            'Humidity': req.Humidity,
            'Soil_Moisture': req.Soil_Moisture
        }])
        scaled_numeric = scaler.transform(numeric_input)[0]
        
        # Combine input matching train.py features list
        features_dict = {
            'Crop': inputs['Crop'],
            'Affected_Part': inputs['Affected_Part'],
            'Temperature': scaled_numeric[0],
            'Humidity': scaled_numeric[1],
            'Soil_Moisture': scaled_numeric[2],
            'Symptom_1': inputs['Symptom_1'],
            'Symptom_2': inputs['Symptom_2']
        }
        
        input_df = pd.DataFrame([features_dict])
        input_df = input_df[['Crop', 'Affected_Part', 'Temperature', 'Humidity', 'Soil_Moisture', 'Symptom_1', 'Symptom_2']]
        
        # Predict class index
        pred_idx = model.predict(input_df)[0]
        
        # Decode back to label name
        disease_name = str(label_le.inverse_transform([pred_idx])[0])
        
        # Get probability if available
        confidence = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(input_df)[0]
            confidence = float(np.max(probs))
            
        # Standard suggestions for diseases
        treatment_map = {
            'Healthy': "No disease detected. Keep monitoring crop health and maintaining normal watering schedules.",
            'Rust': "Apply fungicide containing copper or sulfur. Destroy infected plant parts and avoid overhead watering.",
            'Blight': "Spray contact or systemic fungicide. Clear debris around base and ensure crop rotation next season.",
            'Powdery Mildew': "Apply potassium bicarbonate, neem oil, or horticultural oil. Prune to improve air circulation.",
            'Mosaic Virus': "No cure exists for viral diseases. Remove and destroy infected plants immediately to prevent transmission. Control insect vectors (aphids/whiteflies).",
            'Leaf Spot': "Remove affected leaves. Apply fungicide and ensure adequate spacing between plants to reduce humidity.",
            'Root Rot': "Reduce soil moisture. Improve drainage. Apply fungicide drench if severe; remove severely collapsed plants."
        }
        
        return {
            "disease": disease_name,
            "confidence": confidence,
            "treatment_recommendation": treatment_map.get(disease_name, "Consult local agricultural extension office for diagnosis and treatment plans."),
            "model_used": req.model
        }
    except Exception as e:
        logger.error(f"Disease prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
