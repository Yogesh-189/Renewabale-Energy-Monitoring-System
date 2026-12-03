# ☀️ Renewable Energy Monitoring & Optimization System

An AI-powered, cloud-deployed system that monitors a solar plant, forecasts power output with machine learning, automatically detects faulty inverters, and recommends the best time windows to run flexible loads and charge a battery.

![Status](https://img.shields.io/badge/status-deployed-brightgreen)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker%20%2B%20Render-2496ED)

## 🔗 Live Links

| Resource | Link |
|---|---|
| 📈 Live dashboard | https://renewabale-energy-monitoring-system.onrender.com/dashboard/ |
| 🔌 Backend API (interactive docs) | https://renewabale-energy-monitoring-system.onrender.com/docs |
| 💻 GitHub repository | https://github.com/Yogesh-189/Renewabale-Energy-Monitoring-System.git |

> ⏳ The app runs on Render's free plan and **sleeps when idle**. The first request after a pause can take about a minute to wake it.

## 📌 Problem Statement

Solar plant operators often lack tools to monitor performance in real time, forecast expected output, or catch underperforming equipment automatically. This project closes that gap with a complete software pipeline — from raw sensor data to a live dashboard — that monitors generation, predicts output using machine learning, flags faulty inverters, and recommends when to run flexible loads to maximise solar self-consumption.

## ✨ Features

- **📊 Live Monitoring** — fleet power, daily yield and conversion efficiency per inverter
- **🔮 ML Forecasting** — Random Forest model predicting AC power output (**R² = 0.979** on unseen data)
- **🌤️ Live Weather Forecast** — real satellite-derived irradiance and temperature from Open-Meteo fed through the same model, with a 20-minute cache and rate-limit (HTTP 429) handling
- **🚨 Automatic Fault Detection** — flags inverters that stay below 65% of their forecast for 2 consecutive readings, and groups the alerts into incidents (TOTAL_OUTAGE vs UNDERPERFORMANCE)
- **⚡ Load & Battery Optimization** — recommends when to run EV charging, pumps and appliances, and when to charge a battery, based on the forecast
- **📡 Real-Time Ingestion** — a simulated sensor feed on the plant's own clock (6 virtual inverters, a reading every 8 seconds) that behaves like an MQTT/Kafka stream
- **🔐 Security** — JWT (HS256) login with expiring tokens, brute-force throttling, protected-by-default endpoints and browser-safety headers
- **🌐 REST API** — 16 independent, testable FastAPI endpoints
- **📈 Interactive Dashboard** — one self-contained page with auto-refreshing stats, charts and tables

## 🏗️ Architecture

```
Kaggle dataset ─→ Data pipeline ─┬─→ Forecasting model ─┬─→ Optimization engine ─→ FastAPI backend ─→ Live dashboard
 (solar + weather CSVs)          └─→ Anomaly detection ─┘            ↑
                                  Open-Meteo live weather ───────────┤
                                  Simulated sensor feed (live) ──────┘
```

| Stage | File | Purpose |
|---|---|---|
| Data layer | `data/` | Kaggle "Solar Power Generation Data", Plant 1 (22 inverters, 15-minute readings, May–June 2020) |
| Data pipeline | `src/data_pipeline.py` | Loads, cleans, merges and feature-engineers the CSVs; auto-corrects the dataset's known DC power scale quirk |
| Forecasting model | `src/train_forecast_model.py` | Random Forest Regressor predicting AC power, validated on a time-ordered 80/20 split |
| Anomaly detection | `src/anomaly_detection.py` | Compares actual vs forecast output, confirms sustained faults, groups them into incidents |
| Optimization engine | `src/optimize_schedule.py` | Greedy, explainable scheduling of loads and battery charging |
| Live weather | `src/weather_api.py` | Open-Meteo client: unit conversion, module-temperature estimate, caching, 429 handling |
| Live ingestion | `src/live_ingestion.py` | Simulated real-time sensor feed with a persistent CSV log |
| Security | `src/security.py` | Login, signed tokens, throttling and response headers (standard library only) |
| Backend API | `src/api.py` | FastAPI service exposing everything above and serving the dashboard |
| Dashboard | `dashboard/index.html` | HTML, CSS, JavaScript and Chart.js |
| Deployment | `Dockerfile`, `render.yaml`, `DEPLOYMENT.md` | Container and Render configuration |

## 📈 Results

Measured on the last 20% of the timeline, which the model never saw in training.

| Metric | Value |
|---|---|
| Forecast accuracy (R²) | **0.979** |
| Forecast error (MAE) | 17.94 kW per inverter reading (about 2% of a peak reading) |
| Dominant forecast feature | Irradiation — 99.6% of the model's decisions |
| Inverters monitored | 22 |
| Daylight readings evaluated | 33,270 |
| Faults found | 68 flagged readings = **12 incidents on 9 inverters**; 0 active at the end of the dataset |
| Inverter conversion efficiency | 97.7% (after correcting the dataset's DC scale) |
| Daily energy yield (last recorded day) | 127,963 kWh |
| Optimization example | EV charging, water pump and washing machine all scheduled at 100% estimated solar coverage |

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **ML:** scikit-learn (Random Forest Regressor), joblib
- **Data:** pandas, numpy
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Weather:** Open-Meteo API (no key required)
- **Frontend:** HTML, vanilla JavaScript, Chart.js
- **Security:** JWT (HS256), HMAC, throttling
- **Deployment:** Docker, Render

## 📂 Project Structure

```
solar-monitoring/
├── data/
│   ├── generate_sample_data.py      # synthetic data matching the real schema
│   ├── Plant_1_Generation_Data.csv
│   └── Plant_1_Weather_Sensor_Data.csv
├── src/
│   ├── data_pipeline.py             # load, clean, feature-engineer
│   ├── train_forecast_model.py      # trains the forecasting model
│   ├── anomaly_detection.py         # fault detection + incident grouping
│   ├── optimize_schedule.py         # load / battery scheduling
│   ├── weather_api.py               # Open-Meteo live weather
│   ├── live_ingestion.py            # simulated real-time sensor feed
│   ├── security.py                  # JWT login, throttling, headers
│   └── api.py                       # FastAPI backend
├── dashboard/
│   └── index.html                   # live dashboard
├── models/
│   └── forecast_model.joblib        # trained model (trained at start-up if missing)
├── Dockerfile
├── .dockerignore
├── .gitignore
├── render.yaml
├── DEPLOYMENT.md
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or newer
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Yogesh-189/Renewabale-Energy-Monitoring-System.git
cd Renewabale-Energy-Monitoring-System

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Get the dataset

Download **["Solar Power Generation Data"](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)** by anikannal from Kaggle and place both CSVs in `data/` — or generate synthetic test data:

```bash
python data/generate_sample_data.py
```

### Run the pipeline

```bash
cd src
python data_pipeline.py          # clean & feature-engineer the data
python train_forecast_model.py   # train the forecasting model
python anomaly_detection.py      # test fault detection
python optimize_schedule.py      # test the optimization engine
```

### Launch the API + Dashboard

```bash
cd src
uvicorn api:app --reload --port 8000
```

Open `http://127.0.0.1:8000/docs` for the API docs and `http://127.0.0.1:8000/dashboard/` for the dashboard — the API serves both from one address.

### Docker

```bash
docker build -t solar-monitoring .
docker run -p 8000:8000 solar-monitoring
```

## 🔐 Enabling the Login

The API is open by default for local development. Set these environment variables to protect it:

| Variable | Purpose |
|---|---|
| `AUTH_PASSWORD` | **Required** to switch the login on (use 10+ characters) |
| `AUTH_USERNAME` | Optional, default `admin` |
| `AUTH_SECRET` | Secret used to sign tokens; set a long random value |
| `AUTH_TOKEN_HOURS` | Optional, how long a login lasts (default 8) |

Sign in with `POST /auth/login`, then send `Authorization: Bearer <token>`. Five wrong passwords from one client (or 30 from everyone) within five minutes returns HTTP 429.

## 🔌 API Reference (16 endpoints)

Full interactive docs: https://renewabale-energy-monitoring-system.onrender.com/docs

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check (public) |
| `GET /auth/status` | Whether a login is required (public) |
| `POST /auth/login` | Exchange username + password for a token (public) |
| `GET /generation/latest` | Most recent reading per inverter |
| `GET /weather/latest` | Latest irradiation and temperatures (recorded data) |
| `GET /forecast?hours=6` | ML-predicted output for the next N daylight hours |
| `GET /forecast/live-weather` | Forecast driven by real Open-Meteo weather |
| `POST /forecast/live-weather/from-browser` | Same, with weather fetched by the viewer's browser (fallback when the server is rate-limited) |
| `GET /weather/diagnose` | Step-by-step check of why Open-Meteo can't be reached |
| `GET /anomalies` | Every confirmed underperformance reading |
| `GET /anomalies/incidents` | The same alerts grouped into incidents (recent vs historical) |
| `GET /performance/summary` | Daily/total yield and efficiency per inverter |
| `GET /optimize/schedule` | Recommended load and battery-charge windows |
| `GET /live/status` | Real-time ingestion status |
| `GET /live/latest` | Latest simulated live reading per inverter |
| `GET /live/history?minutes=10` | Recent live readings for charting |

All endpoints except `/health`, `/auth/status` and `/auth/login` require a token once `AUTH_PASSWORD` is set.

## 🗺️ Roadmap

- [x] Data pipeline
- [x] ML forecasting model
- [x] Anomaly detection with incident grouping
- [x] Optimization engine
- [x] REST API (16 endpoints)
- [x] Live dashboard
- [x] Live weather forecast (Open-Meteo)
- [x] Simulated real-time ingestion
- [x] API authentication & security (JWT, throttling, HTTPS headers)
- [x] Docker packaging and cloud deployment (Render)
- [ ] Real MQTT/Kafka ingestion from physical hardware
- [ ] Labelled fault data to measure the detector's false-alarm rate
- [ ] Grouping of faults with a shared cause (several inverters, identical times)
- [ ] Multi-user accounts, roles and token revocation

## ⚠️ Known Limitations

- The plant data is a **fixed May–June 2020 recording**, so dashboard dates for plant numbers and the dispatch plan show 2020. Only the Satellite Weather tab is live.
- The live sensor feed is a **simulator**, not real hardware.
- There are **no labelled fault records**, so no false-alarm rate is claimed. Zero output at midday could be a hardware trip or a data-logging gap.
- The model learned one plant; for another location it estimates what a plant like this would produce under that weather.
- The free Render server sleeps when idle, and its connection to Open-Meteo can be rate-limited.
- The login uses one shared account and has no token revocation; it is active only when `AUTH_PASSWORD` is set.

## 👥 Team

| Name | Roll Number |
|---|---|
| Yogesh H | 20231ISE0122 |
| Ajmeera Pavan Das | 20241ISE3004 |
| Aazam Khan | 20241ISE3002 |

**Project:** Mini Project (CSE7102), PRJ_149 — Presidency University, School of Computer Science and Engineering
