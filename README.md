# 🌾 AgriIntellect AI — AI Agriculture Assistant

**AlgoHub Software House — Machine Learning Internship | Week 8 Capstone Project**

An end-to-end, production-style agricultural intelligence platform that unifies four independent ML pipelines — crop recommendation, fertilizer recommendation, crop yield forecasting, and plant disease diagnostics — into a single interactive dashboard, backed by a REST API.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-4.4-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

AgriIntellect AI combines four ML models trained across the Week 5–7 internship projects into one cohesive product:

| Module | Task Type | Best Model | Score |
|---|---|---|---|
| 🌱 Crop Recommendation | Multiclass Classification | Random Forest | 99.5% Accuracy |
| 🧪 Fertilizer Recommendation | Multiclass Classification | LightGBM | 80.2% Accuracy |
| 📈 Crop Yield Prediction | Regression | XGBoost | R² = 0.948 |
| 🦠 Disease Diagnostics | Multiclass Classification | XGBoost | 92.8% Accuracy |

The app is architected so the **Streamlit dashboard can run standalone** (loading `.pkl` models directly) **or** talk to the **FastAPI backend** — with automatic fallback to local inference if the API is offline. This mirrors how production ML products decouple frontend/backend while staying resilient to service failures.

> 📸 *Add 3–4 screenshots here: Crop Recommendation tab, Yield model-comparison chart, Analytics tab, API docs (`/docs`) page.*
> 🎥 *Add your demo video link here.*
> 🔗 *Add your live Streamlit deployment link here.*

---

## ✨ Key Features

- **Multi-model inference engine** — every module lets users compare predictions across Random Forest, XGBoost, LightGBM, and a Deep Learning baseline side by side.
- **Dual-mode architecture** — FastAPI REST backend (`/api/v1/predict/*`) with a `LocalModelInference` fallback class in the dashboard, so the app never goes down even if the API service isn't running.
- **Live system status indicator** — dashboard sidebar shows real-time API health (`Online` vs `Local Engine Active`).
- **Custom UI design** — glass-card layout, themed CSS, and an `option_menu`-based navigation sidebar instead of default Streamlit styling.
- **Built-in analytics tab** — surfaces model accuracy/F1/R² metrics for transparency instead of hiding them.
- **Typed, validated API** — Pydantic schemas with field-level descriptions and examples, auto-documented via FastAPI's `/docs` (Swagger UI).

---

## 🧠 Model Performance

<details>
<summary><strong>Full metrics (click to expand)</strong></summary>

**Crop Recommendation**
| Model | Accuracy | F1-Score |
|---|---|---|
| Random Forest | 99.5% | 0.995 |
| Deep Learning | 99.1% | 0.991 |
| XGBoost | 99.1% | 0.991 |
| LightGBM | 98.9% | 0.989 |

**Fertilizer Recommendation**
| Model | Accuracy | F1-Score |
|---|---|---|
| LightGBM | 80.2% | 0.779 |
| XGBoost | 79.8% | 0.784 |
| Random Forest | 74.7% | 0.717 |
| Deep Learning | 63.2% | 0.616 |

**Crop Yield Prediction**
| Model | R² | MAE | RMSE |
|---|---|---|---|
| XGBoost | 0.948 | 1.58 | 3.67 |
| Random Forest | 0.920 | 1.79 | 4.57 |
| LightGBM | 0.881 | 2.02 | 5.58 |
| Deep Learning | 0.691 | 4.55 | 8.98 |

**Disease Diagnostics**
| Model | Accuracy | F1-Score |
|---|---|---|
| XGBoost | 92.8% | 0.928 |
| Random Forest | 92.7% | 0.926 |
| LightGBM | 92.0% | 0.920 |
| Deep Learning | 91.0% | 0.911 |

</details>

**📌 Dataset methodology, disclosed honestly:** Crop Recommendation trains on the real-world, publicly sourced [Harvestify crop dataset](https://github.com/Gladiator07/Harvestify) (2,200 records). Fertilizer, Yield, and Disease datasets are synthetically generated (`dataset/generate_data.py`) from domain-realistic agronomic profiles, since no single public dataset covered all four modules with a consistent schema.

An earlier version of the generator produced two data-quality issues that were identified and fixed during review:
1. **Fertilizer labels had a large randomly-assigned fallback class** (unrelated to the input features), which capped accuracy near 49% regardless of model choice. The fallback logic was replaced with a rule that assigns the fertilizer addressing the *dominant* nutrient deficit, plus a small (7%) realistic label-noise rate — accuracy across models rose to **75-80%**, a range consistent with real fertilizer-classification literature.
2. **Disease symptoms were an almost-deterministic proxy for the diagnosis label** (only 15% noise), which inflated accuracy to 98%+ — a classic synthetic-data leakage pattern. Symptom noise was increased to 35% and environmental readings (temperature/humidity/moisture) now carry added Gaussian jitter, bringing accuracy down to a more credible **91-93%**.

Both fixes are visible in `dataset/generate_data.py` and are the reason the metrics in this README differ from an earlier draft of this project. Retraining on real Kaggle-sourced Fertilizer and Disease datasets remains a good next step (see Roadmap).

---

## 🏗️ Architecture

```
┌─────────────────────┐        REST (JSON)        ┌──────────────────────┐
│   Streamlit Frontend │ ─────────────────────────▶│   FastAPI Backend     │
│   (app.py)            │◀───────────────────────── │   (api.py)             │
│                        │                            │                        │
│  • 5 dashboard tabs    │        if API down        │  • /predict/crop       │
│  • Plotly visualizations│  ─────────┐               │  • /predict/fertilizer │
│  • Local fallback engine│           ▼               │  • /predict/yield      │
└─────────────────────┘   LocalModelInference    │  • /predict/disease    │
                            (loads .pkl directly)   │  • /metrics, /health   │
                                                     └──────────────────────┘
                                        │
                                        ▼
                              ┌──────────────────┐
                              │  models/*.pkl      │
                              │  (RF, XGB, LGBM,    │
                              │   DL, scalers,       │
                              │   encoders)           │
                              └──────────────────┘
```

---

## 📁 Project Structure

```
ai-agriculture-assistant/
├── app.py                     # Streamlit dashboard (5 tabs, custom CSS, local inference fallback)
├── api.py                     # FastAPI backend — REST endpoints for all 4 modules
├── train.py                   # Training pipeline for all models
├── train.ipynb                # Exploratory notebook version of training
├── requirements.txt           # Pinned dependencies
├── models/                    # Serialized models, scalers, and encoders (.pkl)
│   ├── crop_*.pkl
│   ├── fert_*.pkl
│   ├── yield_*.pkl
│   ├── disease_*.pkl
│   └── model_metrics.json     # Stored evaluation metrics for the Analytics tab
└── dataset/
    ├── crop_recommendation_data.csv
    ├── fertilizer_recommendation_data.csv
    ├── crop_yield_data.csv
    ├── crop_disease_data.csv
    ├── get_data.py             # Downloads real crop dataset + generates the rest
    └── generate_data.py        # Synthetic dataset generator
```

---

## ⚙️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| ML / Data | Scikit-learn, XGBoost, LightGBM, Pandas, NumPy |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Plotly, streamlit-option-menu |
| Serialization | Joblib |

---

## 🚀 Getting Started

### 1. Clone & set up environment
```bash
git clone https://github.com/<your-username>/ai-agriculture-assistant.git
cd ai-agriculture-assistant
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare data & train models (optional — pretrained `.pkl` files are included)
```bash
python dataset/get_data.py     # fetches real crop dataset + generates the rest
python train.py                # trains all 4 modules and saves models/ + metrics
```

### 3. Run the FastAPI backend
```bash
uvicorn api:app --reload --port 8000
```
Swagger docs available at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit dashboard (in a separate terminal)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser. The dashboard auto-detects whether the API is running; if it isn't, it seamlessly falls back to local model inference.

---

## 🔌 API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service health check |
| `/api/v1/metrics` | GET | Returns stored evaluation metrics for all models |
| `/api/v1/train` | POST | Triggers retraining pipeline |
| `/api/v1/predict/crop` | POST | Predicts recommended crop from soil/climate inputs |
| `/api/v1/predict/fertilizer` | POST | Predicts recommended fertilizer |
| `/api/v1/predict/yield` | POST | Predicts crop yield (tons/hectare) |
| `/api/v1/predict/disease` | POST | Predicts plant disease from symptoms |

**Example request — Crop Recommendation**
```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict/crop \
  -H "Content-Type: application/json" \
  -d '{"n": 50, "p": 40, "k": 35, "temperature": 25.0, "humidity": 70.0, "ph": 6.5, "rainfall": 100.0, "model": "Random Forest"}'
```

---

## 🗺️ Roadmap

- [ ] Replace synthetic Fertilizer & Disease datasets with real-world sourced data
- [ ] Add SHAP-based explainability to predictions
- [ ] Dockerize backend + frontend for one-command deployment
- [ ] Add authentication layer to the API
- [ ] Mobile-responsive dashboard layout

---

## 👤 Author

Built as the Week 8 Capstone for the **AlgoHub Software House Machine Learning Internship Program**.

- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-name](https://linkedin.com/in/your-name)

---

## 📄 License

This project is released under the MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center"><i>🌾 Built with Streamlit, FastAPI, and a genuine interest in what ML can do for agriculture.</i></p>
