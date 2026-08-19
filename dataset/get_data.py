"""
AI Agriculture Assistant - Data Fetcher & Generator
===================================================
This script downloads the official Crop Recommendation dataset
from Gladiator07/Harvestify (GitHub) and generates realistic synthetic
datasets for Fertilizer Recommendation, Crop Yield, and Disease Prediction
to enable robust ML training.
"""

import os
import urllib.request
import pandas as pd
import numpy as np

np.random.seed(42)

# Create dataset directory
os.makedirs('dataset', exist_ok=True)

# Define file paths
CROP_PATH = 'dataset/crop_recommendation_data.csv'
FERT_PATH = 'dataset/fertilizer_recommendation_data.csv'
YIELD_PATH = 'dataset/crop_yield_data.csv'
DISEASE_PATH = 'dataset/crop_disease_data.csv'

CROP_URL = "https://raw.githubusercontent.com/Gladiator07/Harvestify/master/Data-processed/crop_recommendation.csv"

# Shared Constants for Generation
CROPS = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean', 'Barley', 'Potato', 'Groundnut', 'Mustard']
SOIL_TYPES = ['Alluvial', 'Black', 'Red', 'Laterite', 'Sandy', 'Clay', 'Loam']
SEASONS = ['Kharif', 'Rabi', 'Whole Year']

REGIONS = [
    'Andhra Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 'Gujarat',
    'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka', 'Kerala',
    'Madhya Pradesh', 'Maharashtra', 'Odisha', 'Punjab', 'Rajasthan',
    'Tamil Nadu', 'Telangana', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
]

# Profile info for generation
CROP_RECOMMENDATION_PROFILES = {
    'rice':       {'N': (70, 95),  'P': (35, 50), 'K': (35, 45), 'temp': (24, 32), 'hum': (70, 90), 'pH': (5.5, 6.8), 'rain': (120, 280)},
    'maize':      {'N': (55, 80),  'P': (35, 48), 'K': (25, 40), 'temp': (20, 28), 'hum': (55, 80), 'pH': (5.8, 7.2), 'rain': (70, 140)},
    'chickpea':   {'N': (30, 50),  'P': (55, 70), 'K': (70, 90), 'temp': (15, 25), 'hum': (50, 70), 'pH': (5.5, 7.0), 'rain': (50, 90)},
    'kidneybeans':{'N': (15, 30),  'P': (55, 70), 'K': (15, 30), 'temp': (15, 25), 'hum': (50, 65), 'pH': (5.5, 6.5), 'rain': (40, 80)},
    'pigeonpeas': {'N': (15, 30),  'P': (55, 70), 'K': (15, 30), 'temp': (18, 30), 'hum': (45, 65), 'pH': (5.5, 7.0), 'rain': (40, 90)},
    'mothbeans':  {'N': (15, 30),  'P': (35, 50), 'K': (15, 30), 'temp': (24, 35), 'hum': (40, 60), 'pH': (5.5, 7.0), 'rain': (30, 70)},
    'mungbean':   {'N': (15, 30),  'P': (35, 50), 'K': (15, 30), 'temp': (25, 35), 'hum': (70, 90), 'pH': (5.5, 7.0), 'rain': (60, 100)},
    'blackgram':  {'N': (30, 50),  'P': (55, 70), 'K': (15, 30), 'temp': (25, 35), 'hum': (60, 80), 'pH': (5.0, 6.5), 'rain': (50, 90)},
    'lentil':     {'N': (15, 30),  'P': (55, 70), 'K': (15, 30), 'temp': (15, 25), 'hum': (50, 70), 'pH': (5.5, 7.0), 'rain': (40, 90)},
    'pomegranate':{'N': (15, 30),  'P': (10, 20), 'K': (35, 50), 'temp': (20, 32), 'hum': (50, 70), 'pH': (5.5, 7.0), 'rain': (30, 60)},
    'banana':     {'N': (90, 110), 'P': (70, 85), 'K': (45, 60), 'temp': (25, 35), 'hum': (75, 90), 'pH': (6.0, 7.5), 'rain': (80, 150)},
    'mango':      {'N': (15, 30),  'P': (15, 30), 'K': (25, 40), 'temp': (24, 35), 'hum': (45, 60), 'pH': (5.0, 6.5), 'rain': (15, 40)},
    'grapes':     {'N': (15, 30),  'P': (110, 135),'K': (180, 220),'temp': (15, 30), 'hum': (55, 75), 'pH': (4.0, 6.0), 'rain': (50, 100)},
    'watermelon': {'N': (90, 110), 'P': (5, 15),   'K': (45, 60), 'temp': (22, 35), 'hum': (80, 95), 'pH': (5.5, 7.0), 'rain': (60, 110)},
    'muskmelon':  {'N': (90, 110), 'P': (5, 15),   'K': (45, 60), 'temp': (25, 35), 'hum': (80, 95), 'pH': (5.5, 7.0), 'rain': (30, 60)},
    'apple':      {'N': (15, 30),  'P': (110, 135),'K': (180, 220),'temp': (20, 28), 'hum': (50, 70), 'pH': (6.0, 7.5), 'rain': (45, 80)},
    'orange':     {'N': (15, 30),  'P': (5, 15),   'K': (5, 15),  'temp': (15, 35), 'hum': (80, 95), 'pH': (4.0, 6.0), 'rain': (50, 100)},
    'papaya':     {'N': (40, 60),  'P': (40, 60),  'K': (40, 60), 'temp': (22, 32), 'hum': (80, 95), 'pH': (5.5, 6.5), 'rain': (20, 50)},
    'coconut':    {'N': (15, 30),  'P': (5, 15),   'K': (25, 40), 'temp': (25, 30), 'hum': (85, 95), 'pH': (5.0, 6.5), 'rain': (40, 80)},
    'cotton':     {'N': (110, 130), 'P': (35, 50), 'K': (15, 30), 'temp': (22, 35), 'hum': (75, 85), 'pH': (5.5, 7.5), 'rain': (60, 100)},
    'jute':       {'N': (70, 90),  'P': (35, 50), 'K': (35, 50), 'temp': (24, 35), 'hum': (70, 90), 'pH': (6.0, 7.5), 'rain': (120, 200)},
    'coffee':     {'N': (90, 110), 'P': (15, 30), 'K': (25, 40), 'temp': (20, 28), 'hum': (50, 70), 'pH': (6.0, 7.5), 'rain': (120, 200)},
}

CROP_YIELD_PROFILES = {
    'Rice':       {'base_yield': 3.5, 'temp_opt': 28, 'rain_opt': 1400, 'fert_sens': 0.8, 'season': 'Kharif'},
    'Wheat':      {'base_yield': 3.2, 'temp_opt': 22, 'rain_opt': 600,  'fert_sens': 0.7, 'season': 'Rabi'},
    'Maize':      {'base_yield': 2.8, 'temp_opt': 26, 'rain_opt': 800,  'fert_sens': 0.6, 'season': 'Kharif'},
    'Cotton':     {'base_yield': 1.8, 'temp_opt': 30, 'rain_opt': 700,  'fert_sens': 0.5, 'season': 'Kharif'},
    'Sugarcane':  {'base_yield': 65., 'temp_opt': 32, 'rain_opt': 1500, 'fert_sens': 0.9, 'season': 'Whole Year'},
    'Soybean':    {'base_yield': 1.5, 'temp_opt': 27, 'rain_opt': 700,  'fert_sens': 0.4, 'season': 'Kharif'},
    'Barley':     {'base_yield': 2.5, 'temp_opt': 18, 'rain_opt': 500,  'fert_sens': 0.5, 'season': 'Rabi'},
    'Potato':     {'base_yield': 22., 'temp_opt': 20, 'rain_opt': 600,  'fert_sens': 0.85, 'season': 'Rabi'},
    'Groundnut':  {'base_yield': 1.6, 'temp_opt': 28, 'rain_opt': 600,  'fert_sens': 0.45, 'season': 'Kharif'},
    'Mustard':    {'base_yield': 1.2, 'temp_opt': 20, 'rain_opt': 400,  'fert_sens': 0.4, 'season': 'Rabi'},
}

REGION_CLIMATE = {
    'Andhra Pradesh': {'temp': 28, 'rain': 1050, 'humidity': 72},
    'Assam':          {'temp': 25, 'rain': 2200, 'humidity': 80},
    'Bihar':          {'temp': 26, 'rain': 1100, 'humidity': 68},
    'Chhattisgarh':   {'temp': 27, 'rain': 1300, 'humidity': 65},
    'Gujarat':        {'temp': 29, 'rain': 800,  'humidity': 60},
    'Haryana':        {'temp': 25, 'rain': 550,  'humidity': 55},
    'Himachal Pradesh':{'temp': 18, 'rain': 1500, 'humidity': 70},
    'Jharkhand':      {'temp': 26, 'rain': 1200, 'humidity': 67},
    'Karnataka':      {'temp': 27, 'rain': 1100, 'humidity': 68},
    'Kerala':         {'temp': 27, 'rain': 2800, 'humidity': 82},
    'Madhya Pradesh': {'temp': 26, 'rain': 1100, 'humidity': 58},
    'Maharashtra':    {'temp': 27, 'rain': 1000, 'humidity': 62},
    'Odisha':         {'temp': 27, 'rain': 1400, 'humidity': 73},
    'Punjab':         {'temp': 24, 'rain': 600,  'humidity': 55},
    'Rajasthan':      {'temp': 28, 'rain': 400,  'humidity': 45},
    'Tamil Nadu':     {'temp': 29, 'rain': 950,  'humidity': 70},
    'Telangana':      {'temp': 28, 'rain': 900,  'humidity': 65},
    'Uttar Pradesh':  {'temp': 25, 'rain': 900,  'humidity': 62},
    'Uttarakhand':    {'temp': 20, 'rain': 1500, 'humidity': 68},
    'West Bengal':    {'temp': 26, 'rain': 1600, 'humidity': 76},
}

def download_csv(url, local_path):
    try:
        print(f"Downloading from {url}...")
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            with open(local_path, 'wb') as f:
                f.write(response.read())
        print(f"Successfully downloaded to {local_path}")
        return True
    except Exception as e:
        print(f"Failed to download: {e}")
        return False

def generate_crop_recommendation(n_samples=3000):
    data = []
    crops = list(CROP_RECOMMENDATION_PROFILES.keys())
    for _ in range(n_samples):
        crop = np.random.choice(crops)
        profile = CROP_RECOMMENDATION_PROFILES[crop]
        n = max(0, int(np.random.uniform(profile['N'][0] - 10, profile['N'][1] + 10)))
        p = max(0, int(np.random.uniform(profile['P'][0] - 10, profile['P'][1] + 10)))
        k = max(0, int(np.random.uniform(profile['K'][0] - 10, profile['K'][1] + 10)))
        temp = round(np.random.uniform(profile['temp'][0] - 3, profile['temp'][1] + 3), 2)
        hum = round(np.clip(np.random.uniform(profile['hum'][0] - 8, profile['hum'][1] + 8), 15, 100), 2)
        ph = round(np.clip(np.random.uniform(profile['pH'][0] - 0.5, profile['pH'][1] + 0.5), 3.5, 9.5), 2)
        rain = round(max(0, np.random.uniform(profile['rain'][0] - 25, profile['rain'][1] + 25)), 2)
        data.append({'n': n, 'p': p, 'k': k, 'temperature': temp, 'humidity': hum, 'ph': ph, 'rainfall': rain, 'label': crop})
    return pd.DataFrame(data)

def generate_fertilizer_recommendation(n_samples=3000):
    data = []
    # Standard crops in Harvestify Crop dataset:
    crops = list(CROP_RECOMMENDATION_PROFILES.keys())
    for _ in range(n_samples):
        crop = np.random.choice(crops)
        soil_type = np.random.choice(SOIL_TYPES)
        target = CROP_RECOMMENDATION_PROFILES[crop]
        target_n, target_p, target_k = np.mean(target['N']), np.mean(target['P']), np.mean(target['K'])
        
        # Add NPK deficits
        actual_n = max(5, int(target_n + np.random.normal(-20, 25)))
        actual_p = max(5, int(target_p + np.random.normal(-15, 20)))
        actual_k = max(5, int(target_k + np.random.normal(-15, 20)))
        
        temp = round(np.random.uniform(15, 38), 2)
        hum = round(np.random.uniform(30, 90), 2)
        moisture = round(np.random.uniform(15, 75), 2)
        
        def_n = target_n - actual_n
        def_p = target_p - actual_p
        def_k = target_k - actual_k
        
        # Logic to map deficits to specific fertilizer recommendations
        if def_n <= 5 and def_p <= 5 and def_k <= 5:
            fertilizer = 'None'
        elif def_n > 20 and def_p < 10 and def_k < 10:
            fertilizer = 'Urea'
        elif def_p > 15 and def_n > 10 and def_k < 10:
            fertilizer = 'DAP'
        elif def_k > 15 and def_n < 10 and def_p < 10:
            fertilizer = 'MOP'
        elif def_p > 15 and def_n < 5 and def_k < 5:
            fertilizer = 'SSP'
        elif def_n > 10 and def_p > 10 and def_k > 10:
            fertilizer = '19-19-19'
        elif def_n > 10 and def_p > 10 and def_k < 10:
            fertilizer = '20-20-0'
        elif def_n > 5 and def_p > 15 and def_k > 15:
            fertilizer = '10-26-26'
        else:
            opts = ['Urea', 'DAP', 'MOP', '10-26-26', '20-20-0', '19-19-19', 'SSP', 'None']
            fertilizer = np.random.choice(opts, p=[0.25, 0.2, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05])
            
        data.append({
            'Temperature': temp, 'Humidity': hum, 'Moisture': moisture,
            'Soil Type': soil_type, 'Crop Type': crop,
            'Nitrogen': actual_n, 'Phosphorus': actual_p, 'Potassium': actual_k,
            'Label': fertilizer
        })
    return pd.DataFrame(data)

def generate_crop_yield(n_samples=3000):
    records = []
    # Standardize crop list
    crops = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean', 'Barley', 'Potato', 'Groundnut', 'Mustard']
    for _ in range(n_samples):
        crop = np.random.choice(crops)
        region = np.random.choice(REGIONS)
        profile = CROP_YIELD_PROFILES[crop]
        climate = REGION_CLIMATE[region]
        season = profile['season'] if np.random.random() > 0.15 else np.random.choice(SEASONS)
        year = np.random.randint(1997, 2025)
        year_effect = (year - 2010) * 0.008
        area = np.clip(np.random.lognormal(mean=6.5, sigma=1.0), 10, 50000)
        temperature = climate['temp'] + np.random.normal(0, 2.0)
        rainfall = max(50, climate['rain'] + np.random.normal(0, climate['rain'] * 0.2))
        humidity = np.clip(climate['humidity'] + np.random.normal(0, 7), 20, 98)
        soil_type = np.random.choice(SOIL_TYPES, p=[0.25, 0.18, 0.15, 0.10, 0.10, 0.12, 0.10])
        soil_ph = np.clip(np.random.normal(6.5, 0.7), 4.5, 8.8)
        nitrogen = max(5, int(np.random.normal(80, 20)))
        phosphorus = max(3, int(np.random.normal(45, 12)))
        potassium = max(5, int(np.random.normal(50, 15)))
        fertilizer = np.clip(np.random.lognormal(mean=4.6, sigma=0.5), 10, 400)
        pesticide = np.clip(np.random.lognormal(mean=2.4, sigma=0.7), 0.5, 80)
        irrigation = np.random.choice(['Yes', 'No'], p=[0.6, 0.4])
        
        base = profile['base_yield']
        temp_penalty = np.exp(-0.5 * ((temperature - profile['temp_opt']) / 5.5) ** 2)
        rain_ratio = rainfall / profile['rain_opt']
        rain_effect = 1 - 0.25 * (rain_ratio - 1) ** 2 if rain_ratio < 2 else 0.55
        ph_effect = np.exp(-0.5 * ((soil_ph - 6.5) / 1.4) ** 2)
        fert_effect = 1 + profile['fert_sens'] * np.log1p(fertilizer / 100)
        npk_balance = min(nitrogen / 80, phosphorus / 45, potassium / 50)
        npk_effect = 0.75 + 0.25 * min(npk_balance, 1.4)
        irr_boost = 1.12 if irrigation == 'Yes' else 0.90
        soil_mods = {'Alluvial': 1.1, 'Black': 1.05, 'Red': 0.95, 'Laterite': 0.88, 'Sandy': 0.80, 'Clay': 0.92, 'Loam': 1.08}
        soil_effect = soil_mods[soil_type]
        
        crop_yield = max(0.1, (base * temp_penalty * rain_effect * ph_effect * fert_effect * npk_effect * irr_boost * soil_effect * (1 + year_effect)) + np.random.normal(0, base * 0.1))
        production = crop_yield * area
        
        records.append({
            'Region': region, 'Crop': crop, 'Season': season, 'Year': year,
            'Area_hectares': round(area, 2), 'Rainfall_mm': round(rainfall, 2),
            'Temperature_C': round(temperature, 2), 'Humidity_pct': round(humidity, 2),
            'Soil_Type': soil_type, 'Soil_pH': round(soil_ph, 2),
            'Nitrogen_kg_per_ha': nitrogen, 'Phosphorus_kg_per_ha': phosphorus, 'Potassium_kg_per_ha': potassium,
            'Fertilizer_kg_per_ha': round(fertilizer, 2), 'Pesticide_kg_per_ha': round(pesticide, 2),
            'Irrigation': irrigation, 'Production_tons': round(production, 2), 'Yield_tons_per_ha': round(crop_yield, 2)
        })
    return pd.DataFrame(records)

def generate_crop_disease(n_samples=3000):
    data = []
    crops = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean', 'Barley', 'Potato', 'Groundnut', 'Mustard']
    diseases = {
        'Healthy':        {'temp': (18, 32), 'hum': (40, 70), 'moisture': (30, 60), 'part': 'Leaves', 'sym1': 'None', 'sym2': 'None'},
        'Rust':           {'temp': (15, 22), 'hum': (75, 95), 'moisture': (50, 80), 'part': 'Leaves', 'sym1': 'Spots', 'sym2': 'Rust'},
        'Blight':         {'temp': (22, 30), 'hum': (80, 100),'moisture': (60, 90), 'part': 'Leaves', 'sym1': 'Yellowing', 'sym2': 'Lesions'},
        'Powdery Mildew': {'temp': (20, 28), 'hum': (50, 80), 'moisture': (20, 50), 'part': 'Leaves', 'sym1': 'Mold', 'sym2': 'Curling'},
        'Mosaic Virus':   {'temp': (25, 35), 'hum': (40, 70), 'moisture': (30, 60), 'part': 'Fruit',  'sym1': 'Stunting', 'sym2': 'Curling'},
        'Leaf Spot':      {'temp': (18, 26), 'hum': (70, 95), 'moisture': (40, 70), 'part': 'Leaves', 'sym1': 'Spots', 'sym2': 'Necrosis'},
        'Root Rot':       {'temp': (15, 25), 'hum': (80, 100),'moisture': (75, 100),'part': 'Root',   'sym1': 'Wilting', 'sym2': 'Decay'},
    }
    disease_list = list(diseases.keys())
    for _ in range(n_samples):
        crop = np.random.choice(crops)
        disease = np.random.choice(disease_list, p=[0.4, 0.12, 0.12, 0.12, 0.08, 0.1, 0.06])
        profile = diseases[disease]
        temp = round(np.clip(np.random.uniform(profile['temp'][0] - 2, profile['temp'][1] + 2), 10, 45), 2)
        hum = round(np.clip(np.random.uniform(profile['hum'][0] - 5, profile['hum'][1] + 5), 15, 100), 2)
        moisture = round(np.clip(np.random.uniform(profile['moisture'][0] - 5, profile['moisture'][1] + 5), 5, 100), 2)
        part = profile['part']
        if disease != 'Root Rot' and np.random.random() > 0.7:
            part = np.random.choice(['Leaves', 'Stem', 'Fruit'])
        sym1, sym2 = profile['sym1'], profile['sym2']
        if np.random.random() > 0.85 and disease != 'Healthy':
            sym1 = np.random.choice(['Yellowing', 'Spots', 'Wilting', 'Mold', 'Stunting'])
        if np.random.random() > 0.85 and disease != 'Healthy':
            sym2 = np.random.choice(['Necrosis', 'Lesions', 'Rust', 'Decay', 'Curling'])
            
        data.append({'Crop': crop, 'Affected_Part': part, 'Temperature': temp, 'Humidity': hum, 'Soil_Moisture': moisture, 'Symptom_1': sym1, 'Symptom_2': sym2, 'Label': disease})
    return pd.DataFrame(data)

def main():
    # 1. Crop Recommendation Dataset
    if download_csv(CROP_URL, CROP_PATH):
        df = pd.read_csv(CROP_PATH)
        df.columns = [col.lower() for col in df.columns]
        df.to_csv(CROP_PATH, index=False)
        print(f"Loaded and standardized crop dataset: {df.shape}")
    else:
        print("Falling back to synthetic crop recommendation dataset generation...")
        df = generate_crop_recommendation()
        df.to_csv(CROP_PATH, index=False)
        print(f"Generated synthetic crop dataset: {df.shape}")

    # 2. Fertilizer Recommendation Dataset (always generated synthetically for robust training data)
    print("Generating Fertilizer Recommendation Dataset...")
    df_fert = generate_fertilizer_recommendation()
    df_fert.to_csv(FERT_PATH, index=False)
    print(f"Generated fertilizer dataset: {df_fert.shape}")

    # 3. Crop Yield Dataset (always generated to match specific features)
    print("Generating Crop Yield Dataset...")
    df_yield = generate_crop_yield()
    df_yield.to_csv(YIELD_PATH, index=False)
    print(f"Generated yield dataset: {df_yield.shape}")

    # 4. Crop Disease Dataset (always generated to match symptom inputs)
    print("Generating Crop Disease Dataset...")
    df_disease = generate_crop_disease()
    df_disease.to_csv(DISEASE_PATH, index=False)
    print(f"Generated disease dataset: {df_disease.shape}")

    print("\nData loading & generation process finished successfully!")

if __name__ == '__main__':
    main()
