# SolarForecast

An interactive **24-Hour Day-Ahead Solar PV Power Forecasting, Verification, and Operational Analytics** web application built with **Streamlit**, **XGBoost**, **Plotly**, and **pvlib**.

SolarForecast predicts next-day hourly photovoltaic (PV) output using live weather forecasts, continuously verifies forecast accuracy against physics-based simulated PV production, separates weather forecast error from plant performance residuals, and provides rule-based operational alerts and maintenance tracking.

---

## Key Features

- **Main Dashboard**: Displays tomorrow's 24-hour day-ahead PV power forecast, key performance indicators (Peak Power, Peak Production Window, Daily Energy, Operational State), weather inputs, and operational advisories.
- **Interactive Forecast Module**: Supports what-if scenario simulation by adjusting hourly weather parameters (irradiance, temperature, cloud cover, humidity, wind speed, and atmospheric dust/AOD) with physical-bounds checks and variable-cloud advisories.
- **Sequential Verification & Diagnostics**:
  - Tracks daily forecasts across three lifecycle states: **Preliminary Verification (In-Progress Day)**, **Final Verification (Completed Day)**, and **Verification Pending (Upcoming Day)**.
  - Computes a **Weather-Corrected Forecast** (re-evaluating the trained XGBoost model on observed hourly weather) to separate **Weather Forecast Error** from **Residual Performance Difference**.
  - Provides interactive hourly comparison charts, detailed comparison tables, a sequential verification log, and a step-by-step numerical calculation breakdown.
- **Alerts & Operational Status**: Generates rule-based advisories (cloud variability, rain outlook, high temperature, atmospheric dust/AOD, and output deviations), tracks estimated panel cleanliness and soiling loss, and supports maintenance and panel-cleaning scheduling.
- **Reports**: Produces structured daily performance and verification summaries.
- **Settings**: Displays virtual PV plant specifications, data sources, evaluation methodology, and supports one-click model retraining.

---

## Data Sources & Modeling Pipeline

| Component | Source / Method |
|---|---|
| **Historical Weather Data (2024–2025)** | [NASA POWER API](https://power.larc.nasa.gov/) (`ALLSKY_SFC_SW_DWN`, `CLRSKY_SFC_SW_DWN`, `T2M`, `RH2M`, `WS2M`, `CLOUD_AMT`, `AOD_55`) |
| **Day-Ahead Weather Forecasts** | [Open-Meteo Weather API](https://open-meteo.com/) (`shortwave_radiation`, `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m` scaled to 2 m, `cloud_cover`, `precipitation_probability`) |
| **Atmospheric Aerosols (Dust Proxy)** | [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) (CAMS `aerosol_optical_depth` at 550 nm) |
| **Verification Weather Data** | Open-Meteo Forecast Analysis & Previous-Runs API (with NASA POWER climatology fallback) |
| **Simulated PV Production** | Physical `pvlib` model (NREL SPA solar position, Erbs decomposition, Hay-Davies transposition, ASHRAE IAM, SAPM cell temperature, PVWatts DC/AC conversion) for a configurable virtual PV plant |
| **Forecasting Model** | **XGBoost Regressor** trained on 9 hourly features (`Irradiance`, `Clear Sky Irradiance`, `Temperature`, `Humidity`, `Cloud Cover`, `Wind Speed`, `Dust`, `Hour`, `Day of Year`) |

---

## Evaluation Methodology & Transparency

- **Virtual Plant Disclosure**: Because the application is not connected to a live SCADA feed, hourly reference outputs represent **Simulated PV Production** generated from observed weather using standard `pvlib` physical models.
- **Out-of-Sample Validation**: Reported validation metrics are evaluated strictly out-of-sample (trained on 2024 data and tested on 2025 archived day-ahead forecasts), while the deployed production model is trained on the full 2024–2025 dataset (17,544 hourly records).
- **Metric Definitions**:
  - **Accuracy (%)**: Computed strictly over active daylight hours (`Simulated PV > 0` or `Forecast > 0`) as `max(0, 100 × (1 − Σ|Sim − Fcst| / max(ΣSim, ΣFcst)))`.
  - **MAPE (%)**: Computed strictly over valid non-zero daytime hours where `Simulated PV ≥ 5%` of rated plant capacity to prevent dawn/dusk division-by-zero distortion.
  - **MAE (kW), RMSE (kW), and R²**: Evaluated across active daylight hours.
- **Estimated Soiling & AOD Note**: Atmospheric Aerosol Optical Depth (AOD at 550 nm) reflects airborne particulate attenuation rather than direct dust deposition on PV glass; panel cleanliness and soiling losses are therefore presented as estimates and reset when a **Panel Cleaning** event is recorded.

---

## Project Structure

```text
.
├── app.py                  # Streamlit web application (UI & page routing)
├── solar_core.py           # Core ML pipeline, pvlib simulation, metrics, diagnostics, alerts & soiling logic
├── forecast_weather.py     # Open-Meteo weather, previous-runs, and air-quality API client
├── data_processor.py       # NASA POWER data ingestion, preprocessing & physical PV output generation
├── train_model.py          # Standalone script to train and evaluate the XGBoost model
├── main.py                 # Dataset preparation entry point
├── requirements.txt        # Python dependencies
├── solar_cleaned.csv       # Preprocessed hourly dataset (2024–2025)
└── model/
    ├── solar_xgb.json              # Trained XGBoost model
    ├── model_meta.json             # Model metadata, features, and validation metrics
    ├── forecast_log.json           # Sequential day-ahead forecast & verification log
    └── maintenance_schedule.json   # Scheduled maintenance and panel cleaning records
```

---

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application Locally

```bash
streamlit run app.py
```

### 3. Optional: Rebuild Dataset or Retrain Model

```bash
python main.py
python train_model.py
```

### Demo Authentication

The login screen uses configurable environment variables (defaulting to demo credentials if unset):

- `SOLAR_APP_USER` (default: `admin`)
- `SOLAR_APP_PASSWORD` (default: `admin`)

---

## Deployment (Streamlit Community Cloud)

1. Push the project files to a GitHub repository.
2. In **Streamlit Community Cloud**, create a new app connected to the repository and set the main file path to `app.py`.
3. Every commit pushed to the configured branch automatically redeploys the live application.
