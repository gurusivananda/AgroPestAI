"""
predict.py
----------
Inference engine for the Pest Risk Prediction System.

Provides:
  - Single weather dict → risk prediction + confidence
  - Batch forecast list → risk trend
  - Actionable recommendations per risk level
  - Crop-specific advisory lookup
"""

from model_training import load_model
from data_preprocessing import prepare_input, LABEL_MAP, get_feature_importance

# ─── Recommendation Database ──────────────────────────────────────────────────

RECOMMENDATIONS = {
    "Low": {
        "icon": "✅",
        "summary": "Conditions are currently unfavorable for pest outbreaks.",
        "actions": [
            "Continue regular crop monitoring (once a week).",
            "Maintain field sanitation and remove crop debris.",
            "Check irrigation channels for standing water.",
            "Record current conditions for seasonal baseline.",
        ],
        "alert_level": "No Immediate Action Required",
        "color": "#2ECC71",
        "bg_color": "#EAFAF1",
    },
    "Medium": {
        "icon": "⚠️",
        "summary": "Moderate risk detected. Conditions may support limited pest activity.",
        "actions": [
            "Increase field scouting frequency to every 3–4 days.",
            "Set up yellow sticky traps to monitor whitefly / aphid populations.",
            "Avoid excessive nitrogen fertilization — it accelerates soft tissue growth, attracting pests.",
            "Prepare neem-based bio-pesticide solution as a precaution.",
            "Check drainage to reduce leaf wetness duration.",
        ],
        "alert_level": "Preventive Measures Recommended",
        "color": "#F39C12",
        "bg_color": "#FEF9E7",
    },
    "High": {
        "icon": "🚨",
        "summary": "HIGH RISK: Warm, humid conditions are strongly favourable for pest outbreaks.",
        "actions": [
            "Conduct immediate field inspection — focus on leaf undersides and growing tips.",
            "Apply approved insecticide (e.g., Imidacloprid 17.8 SL @ 0.5 ml/L) if infestation confirmed.",
            "Use neem oil spray (5 ml/L) as an organic first-line response.",
            "Alert neighboring farmers to coordinate area-wide pest management.",
            "Avoid irrigation during evening hours to reduce humidity buildup.",
            "Contact local agricultural extension officer for ground-level support.",
            "Document infestation locations for precision re-treatment.",
        ],
        "alert_level": "Immediate Action Required",
        "color": "#E74C3C",
        "bg_color": "#FDEDEC",
    }
}

CROP_ADVISORY = {
    "Rice": {
        "High":   "Monitor for Brown Plant Hopper (BPH) and stem borer. Apply Chlorpyrifos if needed.",
        "Medium": "Scout for leaf folder activity. Use light traps for early detection.",
        "Low":    "Standard weekly scouting sufficient.",
    },
    "Wheat": {
        "High":   "Check for aphid colonies and yellow rust. Apply systemic fungicide/insecticide.",
        "Medium": "Watch for powdery mildew in humid pockets. Improve air circulation.",
        "Low":    "Normal monitoring schedule.",
    },
    "Cotton": {
        "High":   "High bollworm and whitefly risk. Apply pheromone traps. Scout twice daily.",
        "Medium": "Monitor for jassid and mealybug. Install pheromone traps.",
        "Low":    "Weekly scouting and trap monitoring.",
    },
    "Tomato": {
        "High":   "Extreme risk of leaf miner and early blight. Apply Mancozeb + insecticide combo.",
        "Medium": "Watch for fruit borer. Netted covers recommended.",
        "Low":    "Regular scouting for leaf curl virus symptoms.",
    },
    "General": {
        "High":   "General high-risk conditions. Implement integrated pest management (IPM) protocol.",
        "Medium": "Preventive bio-pesticide application recommended.",
        "Low":    "No immediate action needed.",
    }
}


# ─── Core Prediction Functions ────────────────────────────────────────────────

_model = None

def _get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


def predict_risk(weather: dict) -> dict:
    """
    Predict pest risk from a weather dict.
    
    Args:
        weather: dict with keys: temperature, humidity, wind_speed, pressure
    
    Returns:
        dict with: risk_label, confidence, probabilities, recommendations
    """
    model = _get_model()
    X = prepare_input(weather)

    prediction  = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence  = round(float(probabilities[prediction]) * 100, 1)

    risk_label  = LABEL_MAP[prediction]
    recs        = RECOMMENDATIONS[risk_label]

    return {
        "risk_label":     risk_label,
        "risk_index":     int(prediction),           # 0=Low, 1=Med, 2=High
        "confidence":     confidence,
        "probabilities": {
            "Low":    round(float(probabilities[0]) * 100, 1),
            "Medium": round(float(probabilities[1]) * 100, 1),
            "High":   round(float(probabilities[2]) * 100, 1),
        },
        "recommendations": recs,
    }


def predict_forecast_risks(forecast: list) -> list:
    """
    Predict risk for each day in a 5-day forecast.
    
    Args:
        forecast: list of weather dicts (from weather_api.py)
    
    Returns:
        List of dicts with date + risk info
    """
    results = []
    for day in forecast:
        pred = predict_risk(day)
        results.append({
            "date":       day["date"],
            "risk_label": pred["risk_label"],
            "risk_index": pred["risk_index"],
            "confidence": pred["confidence"],
            "temperature": day["temperature"],
            "humidity":   day["humidity"],
        })
    return results


def get_crop_advisory(risk_label: str, crop: str = "General") -> str:
    """Return crop-specific advisory for a given risk level."""
    crop_data = CROP_ADVISORY.get(crop, CROP_ADVISORY["General"])
    return crop_data.get(risk_label, "Monitor regularly.")


def get_sms_alert(weather: dict, city: str, prediction: dict) -> str:
    """Generate an SMS-format alert message."""
    risk = prediction["risk_label"]
    return (
        f"[AgroPest Alert] {city} - {weather['timestamp']}\n"
        f"Pest Risk: {risk.upper()} ({prediction['confidence']}% confidence)\n"
        f"Temp: {weather['temperature']}°C | Humidity: {weather['humidity']}%\n"
        f"Action: {prediction['recommendations']['alert_level']}\n"
        f"Helpline: 1800-180-1551 (Kisan Call Centre)"
    )
