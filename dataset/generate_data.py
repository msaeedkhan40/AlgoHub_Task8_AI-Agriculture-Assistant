"""
AI Agriculture Assistant - Unified Data Generator
=================================================
Generates realistic datasets for:
1. Crop Recommendation (Classification)
2. Fertilizer Recommendation (Classification)
3. Crop Yield Prediction (Regression)
4. Crop Disease Prediction (Classification)
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

# --- Configuration & Shared Constants ---
NUM_SAMPLES = 3000

REGIONS = [
    'Andhra Pradesh', 'Assam', 'Bihar', 'Chhattisgarh', 'Gujarat',
    'Haryana', 'Himachal Pradesh', 'Jharkhand', 'Karnataka', 'Kerala',
    'Madhya Pradesh', 'Maharashtra', 'Odisha', 'Punjab', 'Rajasthan',
    'Tamil Nadu', 'Telangana', 'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
]

CROPS = ['Rice', 'Wheat', 'Maize', 'Cotton', 'Sugarcane', 'Soybean',
         'Barley', 'Potato', 'Groundnut', 'Mustard']

SOIL_TYPES = ['Alluvial', 'Black', 'Red', 'Laterite', 'Sandy', 'Clay', 'Loam']
SEASONS = ['Kharif', 'Rabi', 'Whole Year']

# Crop profile requirements for recommendation (N, P, K, temp, hum, pH, rain)
CROP_RECOMMENDATION_PROFILES = {
    'Rice':       {'N': (70, 95),  'P': (35, 50), 'K': (35, 45), 'temp': (24, 32), 'hum': (70, 90), 'pH': (5.5, 6.8), 'rain': (120, 280)},
    'Wheat':      {'N': (60, 85),  'P': (40, 55), 'K': (30, 45), 'temp': (15, 24), 'hum': (50, 70), 'pH': (6.0, 7.5), 'rain': (50, 100)},
    'Maize':      {'N': (55, 80),  'P': (35, 48), 'K': (25, 40), 'temp': (20, 28), 'hum': (55, 80), 'pH': (5.8, 7.2), 'rain': (70, 140)},
    'Cotton':     {'N': (40, 70),  'P': (30, 45), 'K': (15, 30), 'temp': (22, 35), 'hum': (60, 80), 'pH': (6.0, 8.0), 'rain': (60, 110)},
    'Sugarcane':  {'N': (100, 140), 'P': (50, 70), 'K': (50, 70), 'temp': (25, 38), 'hum': (65, 85), 'pH': (5.6, 7.5), 'rain': (140, 300)},
    'Soybean':    {'N': (20, 40),  'P': (60, 80), 'K': (35, 55), 'temp': (22, 30), 'hum': (60, 80), 'pH': (6.0, 7.0), 'rain': (65, 120)},
    'Barley':     {'N': (40, 65),  'P': (30, 45), 'K': (25, 40), 'temp': (12, 22), 'hum': (45, 65), 'pH': (6.0, 8.0), 'rain': (40, 80)},
    'Potato':     {'N': (80, 110), 'P': (70, 90), 'K': (80, 110),'temp': (15, 22), 'hum': (60, 80), 'pH': (5.2, 6.4), 'rain': (55, 90)},
    'Groundnut':  {'N': (15, 35),  'P': (40, 60), 'K': (20, 35), 'temp': (22, 32), 'hum': (50, 75), 'pH': (6.0, 7.0), 'rain': (50, 100)},
    'Mustard':    {'N': (45, 70),  'P': (35, 50), 'K': (20, 35), 'temp': (14, 23), 'hum': (50, 70), 'pH': (6.0, 7.2), 'rain': (30, 70)},
}

# Crop yield climate baselines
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

# --- Generator Functions ---

def generate_crop_recommendation(n_samples=NUM_SAMPLES):
    """Generate Crop Recommendation Dataset based on profile requirements with noise."""
    data = []
    crops = list(CROP_RECOMMENDATION_PROFILES.keys())
    
    for _ in range(n_samples):
        crop = np.random.choice(crops)
        profile = CROP_RECOMMENDATION_PROFILES[crop]
        
        # Add random variations around the crop's ideal range
        n = int(np.random.uniform(profile['N'][0] - 10, profile['N'][1] + 10))
        p = int(np.random.uniform(profile['P'][0] - 10, profile['P'][1] + 10))
        k = int(np.random.uniform(profile['K'][0] - 10, profile['K'][1] + 10))
        temp = np.random.uniform(profile['temp'][0] - 3, profile['temp'][1] + 3)
        hum = np.random.uniform(profile['hum'][0] - 8, profile['hum'][1] + 8)
        ph = np.random.uniform(profile['pH'][0] - 0.5, profile['pH'][1] + 0.5)
        rain = np.random.uniform(profile['rain'][0] - 25, profile['rain'][1] + 25)
        
        # Clip features to realistic values
        n = max(0, n)
        p = max(0, p)
        k = max(0, k)
        hum = np.clip(hum, 15, 100)
        ph = np.clip(ph, 3.5, 9.5)
        rain = max(0, rain)
        
        data.append({
            'N': n,
            'P': p,
            'K': k,
            'Temperature': round(temp, 2),
            'Humidity': round(hum, 2),
            'pH': round(ph, 2),
            'Rainfall': round(rain, 2),
            'Label': crop
        })
        
    return pd.DataFrame(data)


def generate_fertilizer_recommendation(n_samples=NUM_SAMPLES):
    """Generate Fertilizer Recommendation Dataset based on NPK deficits."""
    data = []
    
    for _ in range(n_samples):
        crop = np.random.choice(CROPS)
        soil_type = np.random.choice(SOIL_TYPES)
        
        # Get target NPK for this crop
        target = CROP_RECOMMENDATION_PROFILES[crop]
        target_n = np.mean(target['N'])
        target_p = np.mean(target['P'])
        target_k = np.mean(target['K'])
        
        # Actual soil NPK has random deficits or surpluses
        actual_n = max(5, int(target_n + np.random.normal(-20, 25)))
        actual_p = max(5, int(target_p + np.random.normal(-15, 20)))
        actual_k = max(5, int(target_k + np.random.normal(-15, 20)))
        
        temp = np.random.uniform(15, 38)
        hum = np.random.uniform(30, 90)
        moisture = np.random.uniform(15, 75)
        
        # Determine recommended fertilizer based on deficits
        def_n = target_n - actual_n
        def_p = target_p - actual_p
        def_k = target_k - actual_k
        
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
            # balanced deficit
            fertilizer = '19-19-19'
        elif def_n > 10 and def_p > 10 and def_k < 10:
            fertilizer = '20-20-0'
        elif def_n > 5 and def_p > 15 and def_k > 15:
            fertilizer = '10-26-26'
        else:
            # Deterministic fallback: pick fertilizer matching the single
            # largest remaining deficit instead of a uniform random guess.
            # This keeps every sample learnable while still leaving realistic
            # overlap between classes (unlike a fully random label).
            deficits = {'Urea': def_n, 'DAP': def_p, 'MOP': def_k}
            dominant = max(deficits, key=deficits.get)
            if deficits[dominant] <= 5:
                fertilizer = 'None'
            else:
                fertilizer = dominant

        # Inject small, realistic label noise (~7%) to simulate real-world
        # measurement error / advisory variation, without making the whole
        # class boundary random.
        if np.random.random() < 0.07:
            fertilizer = np.random.choice(
                ['Urea', 'DAP', 'MOP', '10-26-26', '20-20-0', '19-19-19', 'SSP', 'None']
            )
            
        data.append({
            'Nitrogen': actual_n,
            'Phosphorus': actual_p,
            'Potassium': actual_k,
            'Temperature': round(temp, 2),
            'Humidity': round(hum, 2),
            'Moisture': round(moisture, 2),
            'Soil_Type': soil_type,
            'Crop_Type': crop,
            'Label': fertilizer
        })
        
    return pd.DataFrame(data)


def generate_crop_yield(n_samples=NUM_SAMPLES):
    """Generate Crop Yield Dataset based on weather, inputs, and soil characteristics."""
    records = []
    
    for _ in range(n_samples):
        crop = np.random.choice(CROPS)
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
        
        # Base yield math
        base = profile['base_yield']
        temp_penalty = np.exp(-0.5 * ((temperature - profile['temp_opt']) / 5.5) ** 2)
        
        rain_ratio = rainfall / profile['rain_opt']
        rain_effect = 1 - 0.25 * (rain_ratio - 1) ** 2 if rain_ratio < 2 else 0.55
        
        ph_effect = np.exp(-0.5 * ((soil_ph - 6.5) / 1.4) ** 2)
        fert_effect = 1 + profile['fert_sens'] * np.log1p(fertilizer / 100)
        
        npk_balance = min(nitrogen / 80, phosphorus / 45, potassium / 50)
        npk_effect = 0.75 + 0.25 * min(npk_balance, 1.4)
        
        irr_boost = 1.12 if irrigation == 'Yes' else 0.90
        
        soil_mods = {'Alluvial': 1.1, 'Black': 1.05, 'Red': 0.95, 
                     'Laterite': 0.88, 'Sandy': 0.80, 'Clay': 0.92, 'Loam': 1.08}
        soil_effect = soil_mods[soil_type]
        
        crop_yield = (base * temp_penalty * rain_effect * ph_effect * 
                      fert_effect * npk_effect * irr_boost * soil_effect *
                      (1 + year_effect))
        
        # Add heteroscedastic noise
        noise = np.random.normal(0, crop_yield * 0.08)
        crop_yield = max(0.1, crop_yield + noise)
        
        production = crop_yield * area
        
        records.append({
            'Region': region,
            'Crop': crop,
            'Season': season,
            'Year': year,
            'Area_hectares': round(area, 2),
            'Rainfall_mm': round(rainfall, 2),
            'Temperature_C': round(temperature, 2),
            'Humidity_pct': round(humidity, 2),
            'Soil_Type': soil_type,
            'Soil_pH': round(soil_ph, 2),
            'Nitrogen_kg_per_ha': nitrogen,
            'Phosphorus_kg_per_ha': phosphorus,
            'Potassium_kg_per_ha': potassium,
            'Fertilizer_kg_per_ha': round(fertilizer, 2),
            'Pesticide_kg_per_ha': round(pesticide, 2),
            'Irrigation': irrigation,
            'Production_tons': round(production, 2),
            'Yield_tons_per_ha': round(crop_yield, 2)
        })
        
    return pd.DataFrame(records)


def generate_crop_disease(n_samples=NUM_SAMPLES):
    """Generate Crop Disease Dataset based on crop, environmental triggers, and symptoms."""
    data = []
    
    # Disease options mapping crop and environmental trigger profiles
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
        crop = np.random.choice(CROPS)
        
        # Decide disease based on probabilistic triggers, else fallback
        # Root Rot only affects root, others might affect stem or leaf
        disease = np.random.choice(disease_list, p=[0.4, 0.12, 0.12, 0.12, 0.08, 0.1, 0.06])
        profile = diseases[disease]
        
        # Sample environment values with noise around ideal conditions for the disease
        temp = np.random.uniform(profile['temp'][0] - 2, profile['temp'][1] + 2)
        hum = np.random.uniform(profile['hum'][0] - 5, profile['hum'][1] + 5)
        moisture = np.random.uniform(profile['moisture'][0] - 5, profile['moisture'][1] + 5)
        
        temp = np.clip(temp, 10, 45)
        hum = np.clip(hum, 15, 100)
        moisture = np.clip(moisture, 5, 100)
        
        # Plant part affected
        part = profile['part']
        if disease != 'Root Rot' and np.random.random() > 0.7:
            part = np.random.choice(['Leaves', 'Stem', 'Fruit'])
            
        sym1 = profile['sym1']
        sym2 = profile['sym2']
        
        # Inject realistic symptom noise (misdiagnosis / overlapping symptoms
        # between diseases). The previous 15% noise rate made symptoms an
        # almost perfect proxy for the label, inflating accuracy to ~98%.
        # Raised to 35% so symptoms correlate with but don't fully determine
        # the disease, which is closer to how real field diagnosis behaves.
        if np.random.random() > 0.65 and disease != 'Healthy':
            sym1 = np.random.choice(['Yellowing', 'Spots', 'Wilting', 'Mold', 'Stunting'])
        if np.random.random() > 0.65 and disease != 'Healthy':
            sym2 = np.random.choice(['Necrosis', 'Lesions', 'Rust', 'Decay', 'Curling'])
        # Also blur the environmental signal slightly so temp/humidity/moisture
        # alone can't trivially separate classes either.
        temp += np.random.normal(0, 2.5)
        hum += np.random.normal(0, 4)
        moisture += np.random.normal(0, 4)
        temp = np.clip(temp, 10, 45)
        hum = np.clip(hum, 15, 100)
        moisture = np.clip(moisture, 5, 100)
            
        data.append({
            'Crop': crop,
            'Affected_Part': part,
            'Temperature': round(temp, 2),
            'Humidity': round(hum, 2),
            'Soil_Moisture': round(moisture, 2),
            'Symptom_1': sym1,
            'Symptom_2': sym2,
            'Label': disease
        })
        
    return pd.DataFrame(data)


def main():
    print("Creating dataset directory...")
    os.makedirs('dataset', exist_ok=True)
    
    print("Generating Crop Recommendation Dataset...")
    df_crop = generate_crop_recommendation()
    df_crop.to_csv('dataset/crop_recommendation_data.csv', index=False)
    print(f"Saved crop recommendation data to dataset/crop_recommendation_data.csv (Shape: {df_crop.shape})")
    
    print("Generating Fertilizer Recommendation Dataset...")
    df_fert = generate_fertilizer_recommendation()
    df_fert.to_csv('dataset/fertilizer_recommendation_data.csv', index=False)
    print(f"Saved fertilizer recommendation data to dataset/fertilizer_recommendation_data.csv (Shape: {df_fert.shape})")
    
    print("Generating Crop Yield Dataset...")
    df_yield = generate_crop_yield()
    df_yield.to_csv('dataset/crop_yield_data.csv', index=False)
    print(f"Saved crop yield data to dataset/crop_yield_data.csv (Shape: {df_yield.shape})")
    
    print("Generating Crop Disease Dataset...")
    df_disease = generate_crop_disease()
    df_disease.to_csv('dataset/crop_disease_data.csv', index=False)
    print(f"Saved crop disease data to dataset/crop_disease_data.csv (Shape: {df_disease.shape})")
    
    print("Data Generation Complete!")

if __name__ == '__main__':
    main()
