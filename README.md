# 🌾 AgroPest AI — Pest & Disease Risk Prediction System

> AI-powered real-time pest risk prediction for farmers, built with RandomForest, Streamlit, and OpenWeatherMap.

---

## 📁 Project Structure

```
pest_risk_system/
├── streamlit_app.py        # Main UI — run this
├── weather_api.py          # OpenWeather API + mock data
├── data_preprocessing.py   # Synthetic data generation + feature pipeline
├── model_training.py       # Train, evaluate, and save the model
├── predict.py              # Inference engine + recommendations
├── model/                  # Auto-created on first run
│   ├── pest_risk_model.joblib
│   └── model_meta.json
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Pre-train the model
python model_training.py

# 3. Launch the app
streamlit run streamlit_app.py
```

---

## 🎯 How It Works

### Features Used
| Feature      | Why It Matters |
|--------------|---------------|
| Temperature  | Pest metabolism & reproduction accelerate at 25–35°C |
| Humidity     | High humidity (>70%) promotes fungal growth and soft pest survival |
| Wind Speed   | Low wind concentrates pest populations on host plants |
| Pressure     | Pressure changes correlate with incoming weather fronts |

### Risk Classification
- **LOW**: Cold, dry, or windy conditions — unfavourable for most pests
- **MEDIUM**: Moderate conditions — scout and take preventive action
- **HIGH**: Warm + humid + calm — immediate IPM intervention required

### Model
- **Algorithm**: RandomForestClassifier (200 trees, balanced class weights)
- **Why RF?** Handles non-linear temp×humidity interactions, robust to outliers, provides feature importances
- **Accuracy**: ~96% on test set (5,000 synthetic samples with agronomic labeling rules)

---

## 🔑 Using Live Weather Data

1. Get a free API key at [openweathermap.org](https://openweathermap.org/api)
2. In the sidebar, toggle **"Use Live Weather API"**
3. Enter your city and API key
4. The system auto-fetches and re-predicts every 5 minutes (optional)

---

## 📱 Features
- ✅ Real-time pest risk gauge (Low / Medium / High)
- ✅ 5-day forecast risk trend visualization
- ✅ Crop-specific advisory (Rice, Wheat, Cotton, Tomato)
- ✅ SMS alert simulation (Kisan Call Centre format)
- ✅ Feature importance explainability
- ✅ Confusion matrix + model accuracy dashboard
- ✅ Manual weather input for testing
- ✅ Auto-refresh every 5 minutes

---

## 🌍 Scale-Up Potential
- District → State → National coverage
- Integration with IMD, ICAR, PM-KISAN, eNAM
- Satellite NDVI + IoT soil sensors
- Federated learning across regions

---

*Built for AgriTech Hackathon 2025 | Powered by scikit-learn + Streamlit + OpenWeatherMap*
