"""
streamlit_app.py
----------------
Professional, production-ready Streamlit UI for the
AI-Based Pest and Disease Risk Prediction System.

Run with:
    streamlit run streamlit_app.py
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
import json
import os
from datetime import datetime

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroPest AI | Pest Risk Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS Styling ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global Reset ── */
    .main .block-container { padding: 1.5rem 2rem; max-width: 1400px; }
    body, .stApp { background-color: #F8FAF5; font-family: 'Inter', sans-serif; }

    /* ── Header ── */
    .header-band {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 50%, #388E3C 100%);
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .header-title { color: #fff; font-size: 1.8rem; font-weight: 700; margin: 0; }
    .header-sub   { color: #A5D6A7; font-size: 0.9rem; margin: 0.2rem 0 0 0; }
    .header-badge {
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.3);
        color: #fff;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* ── KPI Cards ── */
    .kpi-card {
        background: #fff;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-top: 4px solid #2E7D32;
        height: 100%;
    }
    .kpi-value { font-size: 1.9rem; font-weight: 700; color: #1B5E20; margin: 0; }
    .kpi-label { font-size: 0.78rem; color: #78909C; text-transform: uppercase;
                 letter-spacing: 0.05em; margin: 0.1rem 0 0 0; }
    .kpi-delta { font-size: 0.8rem; color: #43A047; margin-top: 0.3rem; }

    /* ── Risk Badge ── */
    .risk-high   { background: #FDEDEC; border: 2px solid #E74C3C; }
    .risk-medium { background: #FEF9E7; border: 2px solid #F39C12; }
    .risk-low    { background: #EAFAF1; border: 2px solid #2ECC71; }

    /* ── Section Title ── */
    .section-title {
        font-size: 1rem;
        font-weight: 700;
        color: #2E7D32;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin: 1.2rem 0 0.6rem 0;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    /* ── Recommendation Box ── */
    .rec-box {
        background: #fff;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    }
    .rec-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 0.8rem; }
    .rec-item {
        display: flex; align-items: flex-start; gap: 0.6rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #F1F3F4;
        font-size: 0.9rem; color: #37474F;
    }
    .rec-bullet { color: #2E7D32; font-weight: 700; flex-shrink: 0; }

    /* ── SMS Alert Box ── */
    .sms-box {
        background: #1B2631;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        font-family: 'Courier New', monospace;
        font-size: 0.82rem;
        color: #A9DFBF;
        line-height: 1.8;
        white-space: pre-wrap;
    }

    /* ── Sidebar ── */
    .css-1d391kg { background: #fff !important; }
    section[data-testid="stSidebar"] { background-color: #fff !important; }
    section[data-testid="stSidebar"] .block-container { padding: 1rem; }

    /* ── Sidebar Text — Force dark readable colors ── */
    section[data-testid="stSidebar"] * { color: #1A1A1A !important; }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 { color: #1B5E20 !important; font-weight: 700 !important; }
    section[data-testid="stSidebar"] label { color: #2C3E50 !important; font-weight: 600 !important; font-size: 0.9rem !important; }
    section[data-testid="stSidebar"] p { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] .stSelectbox label { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] .stTextInput label { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] .stToggle label { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] .stSlider label { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] .stSlider .stMarkdown { color: #2C3E50 !important; }
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] .caption { color: #546E7A !important; }
    section[data-testid="stSidebar"] input { color: #1A1A1A !important; background: #F8FAF5 !important; }
    section[data-testid="stSidebar"] .stInfo { color: #1565C0 !important; }
    section[data-testid="stSidebar"] .stWarning { color: #E65100 !important; }
    section[data-testid="stSidebar"] hr { border-color: #C8E6C9 !important; }

    /* ── Fix ALL dropdowns / select boxes everywhere ── */
    div[data-baseweb="select"] { background-color: #fff !important; }
    div[data-baseweb="select"] * { color: #1A1A1A !important; }
    div[data-baseweb="select"] > div { background-color: #fff !important; color: #1A1A1A !important; border: 1.5px solid #A5D6A7 !important; }
    div[data-baseweb="popover"] * { color: #1A1A1A !important; background-color: #fff !important; }
    div[role="listbox"] * { color: #1A1A1A !important; background: #fff !important; }
    div[role="option"] { color: #1A1A1A !important; background: #fff !important; }
    div[role="option"]:hover { background: #E8F5E9 !important; }

    /* ── Fix text inputs ── */
    div[data-baseweb="input"] { background: #F8FAF5 !important; border: 1.5px solid #A5D6A7 !important; border-radius: 8px !important; }
    div[data-baseweb="input"] input { color: #1A1A1A !important; background: transparent !important; font-weight: 500 !important; }
    div[data-baseweb="base-input"] { background: #F8FAF5 !important; }

    /* ── Fix toggle labels ── */
    span[data-testid="stWidgetLabel"] p { color: #2C3E50 !important; font-weight: 600 !important; }
    .stToggle p { color: #2C3E50 !important; }

    /* ── Fix slider ── */
    div[data-testid="stSlider"] label { color: #2C3E50 !important; font-weight: 600 !important; }
    div[data-testid="stSlider"] p { color: #2C3E50 !important; }

    /* ── Metric Cards ── */
    div[data-testid="metric-container"] {
        background: #fff;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #90A4AE;
        font-size: 0.78rem;
        padding: 1.5rem 0 0.5rem 0;
        border-top: 1px solid #ECEFF1;
        margin-top: 2rem;
    }

    /* ── Misc ── */
    .stButton > button {
        background: linear-gradient(135deg, #2E7D32, #43A047);
        color: white; border: none; border-radius: 8px;
        padding: 0.5rem 1.5rem; font-weight: 600;
        transition: transform 0.15s;
    }
    .stButton > button:hover { transform: translateY(-1px); }
    hr { border: none; border-top: 1px solid #ECEFF1; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# ─── Lazy Imports (avoid slow startup) ────────────────────────────────────────

@st.cache_resource(show_spinner="Training AI model… (first run only)")
def load_prediction_model():
    from model_training import load_model, load_meta
    model = load_model()
    meta  = load_meta()
    return model, meta

@st.cache_resource(show_spinner=False)
def load_feature_importance_data():
    from model_training import load_model
    from data_preprocessing import get_feature_importance
    model = load_model()
    return get_feature_importance(model)


# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-band">
    <div>
        <p class="header-title">🌾 AgroPest AI</p>
        <p class="header-sub">AI-Based Pest & Disease Risk Prediction System</p>
    </div>
    <div>
        <span class="header-badge">🟢 LIVE SYSTEM</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar Configuration ────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/wheat.png", width=60)
    st.markdown("## ⚙️ System Configuration")
    st.divider()

    st.markdown("### 📡 Data Source")

    # ── API key stored securely in Streamlit secrets — users never need to enter it ──
    try:
        API_KEY = st.secrets["OPENWEATHER_API_KEY"]
    except:
        API_KEY = ""

    city = st.text_input("🏙️ Enter Your City", value="Hyderabad",
                         placeholder="e.g. Mumbai, Delhi, Chennai")
    use_api = bool(API_KEY)
    api_key = API_KEY

    if use_api:
        st.success("🟢 Live Weather Active")
    else:
        st.info("🔵 Running in Demo Mode")

    st.divider()
    st.markdown("### 🌱 Crop Selection")
    crop = st.selectbox("Select Your Crop", ["General", "Rice", "Wheat", "Cotton", "Tomato"])

    st.divider()
    st.markdown("### 🔄 Auto-Refresh")
    auto_refresh = st.toggle("Refresh every 5 minutes", value=False)
    if auto_refresh:
        st.info("Auto-refresh active. Page updates every 5 min.")

    st.divider()
    st.markdown("### 🎛️ Manual Override")
    st.caption("Test the model with custom values")
    manual_mode  = st.toggle("Enable Manual Input", value=False)

    manual_values = {}
    if manual_mode:
        manual_values["temperature"] = st.slider("Temperature (°C)", 5.0, 45.0, 28.0, 0.5)
        manual_values["humidity"]    = st.slider("Humidity (%)", 10.0, 100.0, 72.0, 1.0)
        manual_values["wind_speed"]  = st.slider("Wind Speed (m/s)", 0.0, 15.0, 3.0, 0.5)
        manual_values["pressure"]    = st.slider("Pressure (hPa)", 985.0, 1030.0, 1010.0, 0.5)

    st.divider()
    st.markdown("""
    <div style='font-size:0.75rem;color:#90A4AE;text-align:center;'>
        Powered by RandomForest + OpenWeather<br>
        <b style='color:#2E7D32;'>AgroPest AI v1.0</b>
    </div>
    """, unsafe_allow_html=True)


# ─── Load Model ───────────────────────────────────────────────────────────────
with st.spinner("Initializing AI Engine…"):
    model, meta = load_prediction_model()

from predict import predict_risk, predict_forecast_risks, get_crop_advisory, get_sms_alert
from weather_api import (get_current_weather, get_5day_forecast,
                          get_mock_weather, get_mock_forecast)


# ─── Fetch Weather ────────────────────────────────────────────────────────────
if manual_mode and manual_values:
    weather  = {**manual_values, "city": "Manual Input",
                "weather_desc": "Custom", "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "is_mock": False}
    forecast = []
elif use_api and api_key:
    with st.spinner(f"Fetching live weather for **{city}**…"):
        weather  = get_current_weather(city, api_key) or get_mock_weather(city)
        forecast = get_5day_forecast(city, api_key) or get_mock_forecast(city)
else:
    weather  = get_mock_weather(city if city else "Hyderabad")
    forecast = get_mock_forecast(city if city else "Hyderabad")

# ─── Predict ──────────────────────────────────────────────────────────────────
prediction    = predict_risk(weather)
forecast_preds = predict_forecast_risks(forecast) if forecast else []
risk_label    = prediction["risk_label"]
recs          = prediction["recommendations"]
crop_advisory = get_crop_advisory(risk_label, crop)
sms_alert     = get_sms_alert(weather, weather.get("city", city), prediction)


# ─── TOP STATUS BAR ───────────────────────────────────────────────────────────
data_badge = "🔴 DEMO DATA" if weather.get("is_mock") else "🟢 LIVE DATA"
ts = weather.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M"))
st.markdown(f"""
<div style='display:flex;justify-content:space-between;align-items:center;
     background:#fff;border-radius:10px;padding:0.6rem 1.2rem;
     box-shadow:0 1px 6px rgba(0,0,0,0.07);margin-bottom:1rem;'>
    <span style='font-size:0.85rem;color:#546E7A;'>
        📍 <b>{weather.get('city','—')}</b> &nbsp;|&nbsp;
        🕐 {ts} &nbsp;|&nbsp;
        ☁️ {weather.get('weather_desc','—')}
    </span>
    <span style='font-size:0.8rem;font-weight:600;
          color:{"#E74C3C" if weather.get("is_mock") else "#27AE60"};'>
        {data_badge}
    </span>
</div>
""", unsafe_allow_html=True)


# ─── MAIN LAYOUT ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.15, 1], gap="large")

# ════════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Risk Gauge + Weather Cards
# ════════════════════════════════════════════════════════════════════════════════
with col_left:

    # Risk Gauge
    st.markdown('<p class="section-title">🎯 Pest Risk Assessment</p>', unsafe_allow_html=True)

    risk_color_map = {"Low": "#2ECC71", "Medium": "#F39C12", "High": "#E74C3C"}
    gauge_value    = {"Low": 17, "Medium": 50, "High": 83}[risk_label]
    gauge_color    = risk_color_map[risk_label]

    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=gauge_value,
        number={"suffix": "", "font": {"size": 1, "color": "rgba(0,0,0,0)"}},
        title={"text": f"<b style='font-size:20px'>{recs['icon']} {risk_label} Risk</b>"
                       f"<br><span style='font-size:13px;color:#607D8B'>"
                       f"Confidence: {prediction['confidence']}%</span>",
               "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickvals": [17, 50, 83],
                     "ticktext": ["LOW", "MEDIUM", "HIGH"], "tickfont": {"size": 12, "color": "#1A1A1A"}},
            "bar":  {"color": gauge_color, "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 34],   "color": "#EAFAF1"},
                {"range": [34, 67],  "color": "#FEF9E7"},
                {"range": [67, 100], "color": "#FDEDEC"},
            ],
            "threshold": {
                "line": {"color": gauge_color, "width": 4},
                "thickness": 0.85, "value": gauge_value
            }
        }
    ))
    fig_gauge.update_layout(
        paper_bgcolor="white", plot_bgcolor="white",
        height=260, margin=dict(l=30, r=30, t=50, b=10),
        font=dict(family="Inter, sans-serif", color="#1A1A1A")
    )
    st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

    # Probability Bar
    probs = prediction["probabilities"]
    fig_probs = go.Figure()
    for label, color in [("Low", "#2ECC71"), ("Medium", "#F39C12"), ("High", "#E74C3C")]:
        fig_probs.add_trace(go.Bar(
            x=[probs[label]], y=["Risk Level"],
            orientation="h", name=label,
            marker_color=color,
            text=f"{label} {probs[label]}%",
            textposition="inside", insidetextanchor="middle",
            textfont=dict(size=12, color="white", family="Inter"),
        ))
    fig_probs.update_layout(
        barmode="stack", showlegend=False,
        paper_bgcolor="white", plot_bgcolor="white",
        height=70, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False),
    )
    st.plotly_chart(fig_probs, use_container_width=True, config={"displayModeBar": False})
    st.caption("Risk probability distribution across all three classes")

    # Weather KPI Cards
    st.markdown('<p class="section-title">🌡️ Current Conditions</p>', unsafe_allow_html=True)
    w1, w2, w3, w4 = st.columns(4)
    kpis = [
        (w1, "🌡️", f"{weather['temperature']}°C", "Temperature",
         "Optimal for pests" if 25 <= weather['temperature'] <= 35 else "Suboptimal"),
        (w2, "💧", f"{weather['humidity']}%", "Humidity",
         "High risk" if weather['humidity'] >= 70 else "Moderate"),
        (w3, "💨", f"{weather['wind_speed']} m/s", "Wind Speed",
         "Calm" if weather['wind_speed'] < 3 else "Breezy"),
        (w4, "🔵", f"{weather['pressure']} hPa", "Pressure", "Normal range"),
    ]
    for col, icon, val, lbl, note in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div style='font-size:1.4rem'>{icon}</div>
                <p class="kpi-value">{val}</p>
                <p class="kpi-label">{lbl}</p>
                <p class="kpi-delta">{note}</p>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Recommendations + Crop Advisory
# ════════════════════════════════════════════════════════════════════════════════
with col_right:
    st.markdown('<p class="section-title">📋 Recommendations</p>', unsafe_allow_html=True)

    risk_css = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}[risk_label]

    actions_html = "".join(
        f'<div class="rec-item"><span class="rec-bullet">▸</span>{a}</div>'
        for a in recs["actions"]
    )
    st.markdown(f"""
    <div class="rec-box {risk_css}">
        <p class="rec-title" style="color:{recs['color']}">
            {recs['icon']} {recs['alert_level']}
        </p>
        <p style='font-size:0.88rem;color:#546E7A;margin-bottom:0.8rem'>{recs['summary']}</p>
        {actions_html}
    </div>
    """, unsafe_allow_html=True)

    # Crop-specific advisory
    st.markdown('<p class="section-title">🌱 Crop Advisory</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="rec-box" style="border-left:4px solid #2E7D32;">
        <p style='font-size:0.82rem;font-weight:700;color:#2E7D32;text-transform:uppercase;
                  letter-spacing:0.05em;margin-bottom:0.4rem;'>
            {crop} — {risk_label} Risk Protocol
        </p>
        <p style='font-size:0.9rem;color:#37474F;margin:0;'>{crop_advisory}</p>
    </div>
    """, unsafe_allow_html=True)

    # SMS Simulation
    st.markdown('<p class="section-title">📱 SMS Alert Simulation</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="sms-box">{sms_alert}</div>', unsafe_allow_html=True)
    if st.button("📤 Send SMS Alert (Simulated)", use_container_width=True):
        st.success("✅ Alert sent to registered farmer contacts! (Simulated)")

    # Model Confidence
    st.markdown('<p class="section-title">🤖 Model Confidence</p>', unsafe_allow_html=True)
    acc = meta.get("accuracy", 0.95)
    conf_col1, conf_col2 = st.columns(2)
    conf_col1.metric("Test Accuracy", f"{acc*100:.1f}%", "RandomForest")
    conf_col2.metric("Prediction Confidence", f"{prediction['confidence']}%",
                     f"{risk_label} Risk")


# ─── FORECAST SECTION ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<p class="section-title">📅 5-Day Pest Risk Forecast</p>', unsafe_allow_html=True)

if forecast_preds:
    fc1, fc2 = st.columns([1.5, 1], gap="large")

    with fc1:
        df_fc = pd.DataFrame(forecast_preds)
        color_seq = [risk_color_map[r] for r in df_fc["risk_label"]]

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Bar(
            x=df_fc["date"], y=df_fc["risk_index"],
            marker_color=color_seq,
            text=df_fc["risk_label"],
            textposition="outside",
            textfont=dict(size=12, family="Inter", color="#1A1A1A"),
            hovertemplate="<b>%{x}</b><br>Risk: %{text}<br>Temp: %{customdata[0]}°C | Humidity: %{customdata[1]}%",
            customdata=list(zip(df_fc["temperature"], df_fc["humidity"])),
            width=0.5
        ))
        fig_fc.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            height=280, margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(tickvals=[0, 1, 2], ticktext=["Low", "Medium", "High"],
                       showgrid=True, gridcolor="#E0E0E0", range=[-0.3, 3],
                       tickfont=dict(color="#1A1A1A", size=12),
                       title=dict(text="Risk Level", font=dict(color="#333333"))),
            xaxis=dict(showgrid=False, tickfont=dict(color="#1A1A1A", size=12)),
            font=dict(family="Inter, sans-serif", size=12, color="#1A1A1A"),
            showlegend=False
        )
        st.plotly_chart(fig_fc, use_container_width=True, config={"displayModeBar": False})

    with fc2:
        # Temperature + Humidity dual-axis line chart
        fig_wf = go.Figure()
        fig_wf.add_trace(go.Scatter(
            x=df_fc["date"], y=df_fc["temperature"],
            mode="lines+markers", name="Temp (°C)",
            line=dict(color="#E74C3C", width=2.5),
            marker=dict(size=7)
        ))
        fig_wf.add_trace(go.Scatter(
            x=df_fc["date"], y=df_fc["humidity"],
            mode="lines+markers", name="Humidity (%)",
            line=dict(color="#3498DB", width=2.5, dash="dot"),
            marker=dict(size=7), yaxis="y2"
        ))
        fig_wf.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            height=280, margin=dict(l=10, r=50, t=20, b=10),
            yaxis=dict(title=dict(text="Temp (°C)", font=dict(color="#E74C3C")), showgrid=True, gridcolor="#E0E0E0",
                       tickfont=dict(color="#1A1A1A", size=11)),
            yaxis2=dict(title=dict(text="Humidity (%)", font=dict(color="#3498DB")), overlaying="y", side="right",
                        showgrid=False, tickfont=dict(color="#1A1A1A", size=11)),
            legend=dict(x=0, y=1.12, orientation="h", font=dict(color="#1A1A1A")),
            font=dict(family="Inter, sans-serif", size=11, color="#1A1A1A"),
            xaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig_wf, use_container_width=True, config={"displayModeBar": False})

else:
    st.info("Enable the API or use demo mode to see 5-day forecast visualization.")


# ─── MODEL ANALYTICS ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<p class="section-title">📊 Model Analytics & Explainability</p>',
            unsafe_allow_html=True)

ma1, ma2 = st.columns(2, gap="large")

with ma1:
    st.markdown("**Feature Importance**")
    try:
        fi_df = load_feature_importance_data()
        fig_fi = px.bar(
            fi_df, x="importance", y="feature",
            orientation="h", color="importance",
            color_continuous_scale=["#A5D6A7", "#2E7D32"],
            text="importance",
            labels={"importance": "Importance (%)", "feature": ""},
        )
        fig_fi.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_fi.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            height=220, margin=dict(l=5, r=20, t=10, b=10),
            coloraxis_showscale=False, showlegend=False,
            font=dict(family="Inter, sans-serif", size=11, color="#1A1A1A"),
            xaxis=dict(showgrid=True, gridcolor="#E0E0E0",
                       tickfont=dict(color="#1A1A1A", size=11),
                       title=dict(text="Importance (%)", font=dict(color="#1A1A1A"))),
            yaxis=dict(showgrid=False, tickfont=dict(color="#1A1A1A", size=11))
        )
        st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})
    except Exception as e:
        st.error(f"Feature importance unavailable: {e}")

with ma2:
    st.markdown("**Confusion Matrix**")
    if "confusion_matrix" in meta:
        cm_data = meta["confusion_matrix"]
        labels  = ["Low", "Medium", "High"]
        fig_cm = go.Figure(go.Heatmap(
            z=cm_data, x=labels, y=labels,
            colorscale=[[0, "#F8FAF5"], [1, "#1B5E20"]],
            text=cm_data, texttemplate="%{text}",
            textfont=dict(size=14, color="black"),
            showscale=False,
        ))
        fig_cm.update_layout(
            paper_bgcolor="white", plot_bgcolor="white",
            height=220, margin=dict(l=60, r=10, t=30, b=40),
            xaxis=dict(title=dict(text="Predicted", font=dict(color="#1A1A1A")), side="bottom",
                       tickfont=dict(color="#1A1A1A", size=12)),
            yaxis=dict(title=dict(text="Actual", font=dict(color="#1A1A1A")),
                       tickfont=dict(color="#1A1A1A", size=12)),
            font=dict(family="Inter, sans-serif", size=11, color="#1A1A1A"),
        )
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})
    else:
        st.info("Run model_training.py to generate confusion matrix data.")

# Model metrics summary
if meta:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy",    f"{meta.get('accuracy',0)*100:.2f}%")
    m2.metric("CV Accuracy",      f"{meta.get('cv_mean',0)*100:.2f}%")
    m3.metric("CV Std Dev",       f"±{meta.get('cv_std',0)*100:.2f}%")
    m4.metric("Training Samples", f"{meta.get('n_train',0):,}")


# ─── SCALING ROADMAP ──────────────────────────────────────────────────────────
with st.expander("🚀 Scale-Up Roadmap & Real-World Deployment", expanded=False):
    st.markdown("""
    ### How AgroPest AI Scales to Production

    **Phase 1 — District Level**
    - Integrate with 50+ weather stations (India Meteorological Dept API)
    - Add soil moisture sensor data (IoT integration)
    - Deploy as mobile-first PWA for farmer access

    **Phase 2 — State Level**
    - Crop-specific models trained on 5-year outbreak records (ICAR datasets)
    - Heat-map dashboards for state agriculture departments
    - Automated SMS/IVR alerts via BSNL / Airtel Farmer Platform

    **Phase 3 — National Advisory System**
    - Federated learning across states (privacy-preserving)
    - Integration with PM-KISAN farmer database
    - API endpoints for integration with eNAM, Agristack
    - Satellite imagery (NDVI) for large-scale monitoring

    **Why Temperature & Humidity Drive Pest Risk:**
    - Most insects are poikilothermic (cold-blooded) — their metabolism, reproduction,
      and life cycle directly accelerate at 25–35°C
    - High humidity (>70%) promotes fungal spore germination and soft-bodied pest
      survival (aphids, whitefly, mites)
    - Low wind speed means pests aren't dispersed — they concentrate on host plants
    """)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="footer">
    🌾 AgroPest AI &nbsp;|&nbsp; Built for Hackathon 2025 &nbsp;|&nbsp;
    Powered by RandomForest + OpenWeatherMap &nbsp;|&nbsp;
    Last updated: {datetime.now().strftime('%H:%M:%S')}
</div>
""", unsafe_allow_html=True)

# ─── Auto-Refresh ─────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(300)
    st.rerun()
