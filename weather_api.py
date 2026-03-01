"""
weather_api.py
--------------
Handles all OpenWeatherMap API interactions.
- Current weather data
- 5-day forecast data
- Fallback mock data for demo/offline mode
"""

import requests
import os
from datetime import datetime
from typing import Optional


# ─── Constants ────────────────────────────────────────────────────────────────
BASE_URL = "https://api.openweathermap.org/data/2.5"
FORECAST_URL = f"{BASE_URL}/forecast"
CURRENT_URL = f"{BASE_URL}/weather"


# ─── Core Functions ───────────────────────────────────────────────────────────

def get_current_weather(city: str, api_key: str) -> Optional[dict]:
    """
    Fetch current weather for a given city.
    Returns a normalized dict or None on failure.
    """
    try:
        params = {"q": city, "appid": api_key, "units": "metric"}
        response = requests.get(CURRENT_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        return _parse_current(data)
    except requests.exceptions.RequestException as e:
        print(f"[WeatherAPI] Error fetching current weather: {e}")
        return None


def get_5day_forecast(city: str, api_key: str) -> Optional[list]:
    """
    Fetch 5-day / 3-hour forecast for a given city.
    Returns a list of daily summarized records or None on failure.
    """
    try:
        params = {"q": city, "appid": api_key, "units": "metric", "cnt": 40}
        response = requests.get(FORECAST_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        return _parse_forecast(data)
    except requests.exceptions.RequestException as e:
        print(f"[WeatherAPI] Error fetching forecast: {e}")
        return None


def get_mock_weather(city: str = "Demo City") -> dict:
    """
    Returns realistic mock weather data for demo / offline mode.
    Simulates a warm, humid tropical farming environment.
    """
    import random
    base_temp = 28 + random.uniform(-3, 5)
    return {
        "city": city,
        "temperature": round(base_temp, 1),
        "humidity": round(70 + random.uniform(-10, 15), 1),
        "wind_speed": round(3.5 + random.uniform(-1, 3), 1),
        "pressure": round(1008 + random.uniform(-5, 5), 1),
        "weather_desc": "Partly Cloudy",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "is_mock": True
    }


def get_mock_forecast(city: str = "Demo City") -> list:
    """Returns 5 days of mock forecast data."""
    import random
    from datetime import timedelta
    forecast = []
    base_date = datetime.now()
    for i in range(5):
        day = base_date + timedelta(days=i)
        forecast.append({
            "date": day.strftime("%b %d"),
            "temperature": round(26 + random.uniform(-2, 6), 1),
            "humidity": round(65 + random.uniform(-5, 20), 1),
            "wind_speed": round(3 + random.uniform(0, 4), 1),
            "pressure": round(1008 + random.uniform(-6, 6), 1),
        })
    return forecast


# ─── Parsers ──────────────────────────────────────────────────────────────────

def _parse_current(data: dict) -> dict:
    return {
        "city": data.get("name", "Unknown"),
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "wind_speed": data["wind"]["speed"],
        "pressure": data["main"]["pressure"],
        "weather_desc": data["weather"][0]["description"].title(),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "is_mock": False
    }


def _parse_forecast(data: dict) -> list:
    """Aggregate 3-hourly data into daily summaries."""
    from collections import defaultdict
    daily = defaultdict(list)
    for item in data.get("list", []):
        date = datetime.fromtimestamp(item["dt"]).strftime("%b %d")
        daily[date].append({
            "temperature": item["main"]["temp"],
            "humidity": item["main"]["humidity"],
            "wind_speed": item["wind"]["speed"],
            "pressure": item["main"]["pressure"],
        })

    result = []
    for date, readings in list(daily.items())[:5]:
        avg = lambda key: round(sum(r[key] for r in readings) / len(readings), 1)
        result.append({
            "date": date,
            "temperature": avg("temperature"),
            "humidity": avg("humidity"),
            "wind_speed": avg("wind_speed"),
            "pressure": avg("pressure"),
        })
    return result
