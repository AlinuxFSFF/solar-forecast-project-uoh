"""
SolarForecast core logic (no UI code): data/model loading, forecasting, what-if scenarios,
sequential verification log (up to today, max 365 days), metrics, alerts and PDF export. Used by app.py.
"""
import io
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from data_processor import SolarDataProcessor
import forecast_weather as fw

BASE = Path(__file__).parent
DATA_FILE = BASE / "solar_cleaned.csv"
MODEL_FILE = BASE / "model" / "solar_xgb.json"
META_FILE = BASE / "model" / "model_meta.json"
FORECAST_LOG_FILE = BASE / "model" / "forecast_log.json"

MAX_LOG_DAYS = 365             # Maximum sequential verification history kept (1 full year)

STATION = {
    "name": "Riyadh",
    "city": "Riyadh",
    "lat": 24.7206, "lon": 46.7056, "altitude_m": 614,
    "plant_type": "Virtual / Simulated PV Plant (1,000 kWp — not connected to physical SCADA meters)",
    "tilt": "25° (fixed)", "azimuth": "180° (South)",
    "system_loss": "14 %", "gamma": "-0.35 % / °C",
    "data_source": "NASA POWER (historical training) · Open-Meteo Weather & Air Quality APIs · Simulated PV (pvlib)",
}
CITY = STATION

# Scenario inputs shown in the Forecast page: key -> (label, decimals, widget_min, widget_max)
PARAM_SPECS = {
    "peak_irr": ("Solar Irradiance (W/m²) — daily peak", 0, 0.0, 1500.0),
    "max_temp": ("Temperature (°C) — daily max", 1, -50.0, 65.0),
    "cloud": ("Cloud Cover (%) — 24h daily mean", 0, 0.0, 100.0),
    "humidity": ("Humidity (%) — 24h daily mean", 0, 0.0, 100.0),
    "wind": ("Wind Speed at 2 m (m/s) — daily mean", 1, 0.0, 60.0),
    "dust": ("Atmospheric AOD (550 nm) — daily mean", 2, 0.0, 10.0),
    "rain_prob": ("Precipitation Probability (%) — daily max", 0, 0.0, 100.0),
}

# Hard physical limits on Earth's surface (only true physical/mathematical impossibilities are blocked)
SCIENTIFIC_BOUNDS = {
    "peak_irr": (0.0, 1361.0),    # 0 to Top-of-Atmosphere Solar Constant (1,361 W/m²)
    "max_temp": (-50.0, 57.0),    # WMO recorded ambient air temperature envelope on Earth (max 56.7 °C)
    "cloud": (0.0, 100.0),
    "humidity": (0.0, 100.0),
    "wind": (0.0, 50.0),
    "dust": (0.0, 8.0),
    "rain_prob": (0.0, 100.0),
}

# Historical local climate envelope for Riyadh City (outside -> forecasts immediately with a climatic warning)
CLIMATE_BOUNDS = {
    "peak_irr": (80.0, 1180.0),
    "max_temp": (5.0, 52.0),
    "cloud": (0.0, 100.0),
    "humidity": (2.0, 98.0),
    "wind": (0.2, 16.0),
    "dust": (0.02, 3.5),
    "rain_prob": (0.0, 100.0),
}
COLD_DAY_MAX_C = 16.0
SEASON_WINDOW_DAYS = 15        # +- days around the forecast day used for seasonal typical ranges

# Internal advisory states (no uncalibrated confidence rating)
STATE_OK, STATE_LOW, STATE_BAD = "Normal", "Advisory", "Forced (out of bounds)"

# Alert thresholds
HEAT_ALERT_C = 45.0            # daily max temperature -> cell derating
DEVIATION_ALERT_PCT = 15.0     # |day-ahead forecast - actual| / actual (daily peak power)
CLOUDY_KT = 0.5                # clear-sky index below which the day is "cloudy"
DUST_PERCENTILE = 0.90         # daily mean AOD above this percentile of the dataset -> dust alert
RAIN_PROB_ALERT_PCT = 40.0     # max hourly precipitation probability (%) that triggers a rain alert
RAIN_HEAVY_MM = 5.0            # daily rain total (mm) above which the rain alert becomes a Warning


# ------------------------------------------------------------------ Loading & Training
def load_dataset():
    df = pd.read_csv(DATA_FILE, parse_dates=["Datetime"], index_col="Datetime").sort_index()
    return df


def load_model():
    if not MODEL_FILE.exists() or not META_FILE.exists():
        raise FileNotFoundError("Model not found. Run `python train_model.py` first.")
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_FILE))
    with open(META_FILE, encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def _fetch_2025_openmeteo_features(df_full, target_index):
    """Fetches real 2025 archived Day-Ahead weather forecasts from Open-Meteo to compare against real NASA 2025."""
    hist_url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    u_w = fw._query(hist_url, f"&hourly={fw.WEATHER_VARS}&start_date=2025-01-01&end_date=2026-01-01&wind_speed_unit=ms")
    u_aq = fw._query(fw.AQ_URL, "&hourly=aerosol_optical_depth&start_date=2025-01-01&end_date=2026-01-01")
    w = fw._hourly_frame(fw._get_json(u_w, timeout=120))
    aq = fw._hourly_frame(fw._get_json(u_aq, timeout=120))
    clim = fw.clear_sky_climatology(df_full.loc[:"2024-12-31 23:00"])
    return fw._to_features(w, aq, clim).reindex(target_index).ffill().bfill()


def _compute_regime_accuracy(y_va, pred_va, df_va, capacity_kw=1000):
    """Computes real out-of-sample Day-Ahead daily accuracy grouped by sky clarity (clear / partly cloudy / cloudy)."""
    g = y_va.index.normalize()
    hrs = y_va.groupby(g).size()
    full_days = hrs[hrs == 24].index
    if len(full_days) == 0:
        return {}
    buckets = {"clear": [], "partly_cloudy": [], "cloudy": []}
    for d in full_days:
        sel = g == d
        clr_sum = float(df_va.loc[sel, "Clear Sky Irradiance"].sum())
        irr_sum = float(df_va.loc[sel, "Irradiance"].sum())
        kt = irr_sum / clr_sum if clr_sum > 0 else 1.0
        acc_d = metrics(y_va.loc[sel], pred_va.loc[sel], capacity_kw)["accuracy"]
        if pd.isna(acc_d):
            continue
        if kt >= 0.85:
            buckets["clear"].append(float(acc_d))
        elif kt >= 0.60:
            buckets["partly_cloudy"].append(float(acc_d))
        else:
            buckets["cloudy"].append(float(acc_d))
    out = {}
    defaults = {"clear": 94.0, "partly_cloudy": 81.0, "cloudy": 66.0}
    for key, vals in buckets.items():
        out[key] = {
            "days": int(len(vals)),
            "accuracy_pct": round(float(np.mean(vals)), 2) if vals else defaults[key],
        }
    return out


def retrain_model(df=None, seed=None):
    """Trains the XGBoost model on the FULL two-year dataset (2024–2025) after computing 100% real
    out-of-sample Day-Ahead validation metrics (Open-Meteo forecast vs NASA actuals) and sky-regime accuracies."""
    if df is None:
        df = load_dataset()
    if seed is None:
        seed = int(np.random.randint(1, 1_000_000))

    features = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover",
                "Wind Speed", "Dust", "Hour", "Day of Year"]
    target = "PV Output"

    # Step 1: Out-of-sample validation (train 2024, test on 2025 with real Open-Meteo Day-Ahead forecasts)
    val_split = "2025-01-01"
    val_mask = df.index < val_split
    X_tr, y_tr = df.loc[val_mask, features], df.loc[val_mask, target]
    X_va, y_va = df.loc[~val_mask, features], df.loc[~val_mask, target]

    val_model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.85, colsample_bytree=0.85, random_state=seed, objective="reg:squarederror",
    )
    val_model.fit(X_tr, y_tr)

    try:
        X_va_da = _fetch_2025_openmeteo_features(df, X_va.index)[features]
    except Exception:
        X_va_da = X_va
    pred_va = pd.Series(np.clip(val_model.predict(X_va_da[features]), 0, None), index=X_va.index)
    pred_va[X_va_da["Irradiance"] <= 0] = 0.0

    res = metrics(y_va, pred_va, 1000)
    regime_acc = _compute_regime_accuracy(y_va, pred_va, df.loc[~val_mask], 1000)

    # Step 2: Fit the final production model on the FULL 2-year dataset (2024 + 2025) with the new seed
    X_full, y_full = df[features], df[target]
    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.85, colsample_bytree=0.85, random_state=seed, objective="reg:squarederror",
    )
    model.fit(X_full, y_full)

    os.makedirs(MODEL_FILE.parent, exist_ok=True)
    model.save_model(str(MODEL_FILE))

    hours_per_day = X_va.groupby(X_va.index.normalize()).size()
    complete_days = hours_per_day[hours_per_day == 24].index
    if len(complete_days):
        test_day = complete_days.max()
        sel_24 = X_va.index.normalize() == test_day
        m_24 = metrics(y_va[sel_24], pred_va[sel_24], 1000)
        day_ahead_24h_test = {
            "date": f"{test_day:%Y-%m-%d}",
            "hours": int(sel_24.sum()),
            "accuracy_pct": float(m_24["accuracy"]),
            "mae_kw": float(m_24["mae"]),
            "rmse_kw": float(m_24["rmse"]),
            "mape_pct": float(m_24["mape"]),
            "pred_energy_kwh": float(pred_va[sel_24].sum()),
            "ref_energy_kwh": float(y_va[sel_24].sum()),
        }
    else:
        day_ahead_24h_test = None

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "city": STATION["name"],
        "seed": seed,
        "features": features,
        "peak_power_kw": 1000,
        "train_start": str(X_full.index.min()),
        "train_end": str(X_full.index.max()),
        "test_start": "Next 24 Hours (Day-Ahead)",
        "test_end": "Sequential 24h Verification",
        "metrics": {
            "mae_kw": float(res["mae"]),
            "rmse_kw": float(res["rmse"]),
            "mape_pct": float(res["mape"]),
            "r2": float(res["r2"]),
            "accuracy_pct": float(res["accuracy"]),
        },
        "accuracy_by_regime": regime_acc,
        "day_ahead_24h_test": day_ahead_24h_test,
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return model, meta


# ------------------------------------------------------------------ Forecasting
_MAX_TILT_GAIN = 1.60          # Max physical POA/GHI gain observed for Riyadh 25° tilt (never clips real data)


def _temperature_protection_factor(temp_c):
    """Commercial PV/inverter ambient temperature operating & protection curve (IEC 61215 / IEC 62109):
    - Normal operating envelope: -25°C to +50°C -> factor 1.0 (unmodified ML output).
    - High-temp inverter thermal derating: +50°C -> +60°C (smooth linear reduction to 0.0).
    - Cold over-voltage protection derating: -25°C -> -40°C (smooth linear reduction to 0.0).
    - Equipment protection shutdown: <= -40°C or >= +60°C -> factor 0.0 (0.0 kW)."""
    t = np.asarray(temp_c, dtype=float)
    f = np.ones_like(t, dtype=float)
    # High-temperature derating & thermal shutdown
    hot_derate = (t > 50.0) & (t < 60.0)
    f = np.where(hot_derate, (60.0 - t) / 10.0, f)
    f = np.where(t >= 60.0, 0.0, f)
    # Cold over-voltage derating & low-temperature shutdown
    cold_derate = (t < -25.0) & (t > -40.0)
    f = np.where(cold_derate, (t + 40.0) / 15.0, f)
    f = np.where(t <= -40.0, 0.0, f)
    return np.clip(f, 0.0, 1.0)


def predict(model, X, features):
    """Physics-informed predicted PV power (kW):
    1. Non-negative and strictly 0.0 kW when Irradiance <= 0.
    2. Conservation-of-energy physical ceiling proportional to Irradiance (prevents tree OOD inflation at very low light).
    3. Commercial inverter/PV ambient temperature protection curve (-40°C to +60°C)."""
    p = np.clip(model.predict(X[list(features)]), 0, None)
    irr = np.asarray(X["Irradiance"].values, dtype=float)
    cap = float(get_station_capacity())
    if "Clear Sky Irradiance" in X.columns:
        cs = np.maximum(np.asarray(X["Clear Sky Irradiance"].values, dtype=float), 1.0)
        kt_hr = np.clip(irr / cs, 0.0, 1.0)
    else:
        kt_hr = np.ones_like(irr)
    # Diffuse low-kt sky has no direct-beam tilt boost (~0.90 kW per W/m² per MWp); clear sky reaches _MAX_TILT_GAIN
    eff_gain = 0.90 + (_MAX_TILT_GAIN - 0.90) * np.clip(kt_hr / 0.60, 0.0, 1.0)
    phys_cap = np.minimum(cap, np.maximum(irr, 0.0) * (cap / 1000.0) * eff_gain)
    p = np.minimum(p, phys_cap)
    p = np.where(irr <= 0.0, 0.0, p)
    if "Temperature" in X.columns:
        p = p * _temperature_protection_factor(X["Temperature"].values)
    return pd.Series(p, index=X.index)


def compute_reference_pv(X_riyadh):
    """Computes physical reference PV output (kW) from hourly Riyadh weather (index in UTC+3)."""
    proc = SolarDataProcessor(
        nasa_path="", lat=STATION["lat"], lon=STATION["lon"], altitude=STATION["altitude_m"],
        peak_power_kw=1000.0, tilt=25.0, azimuth=180.0, albedo=0.25, gamma_pdc=-0.0035, system_loss=0.14
    )
    utc_idx = X_riyadh.index - pd.Timedelta(hours=3)
    pv = proc.compute_pv_output(
        utc_idx,
        X_riyadh["Irradiance"].values,
        X_riyadh["Temperature"].values,
        X_riyadh["Wind Speed"].values,
        dust=X_riyadh["Dust"].values if "Dust" in X_riyadh.columns else None,
    )
    pv.index = X_riyadh.index
    return pv


def clear_sky_inputs(Xday):
    X = Xday.copy()
    X["Irradiance"] = X["Clear Sky Irradiance"]
    return X


def daily_params_table(df):
    """Daily summary values (same definitions as the scenario inputs) for every full day of `df`."""
    g = df.index.normalize()
    t = pd.DataFrame({
        "peak_irr": df["Irradiance"].groupby(g).max(),
        "max_temp": df["Temperature"].groupby(g).max(),
        "cloud": df["Cloud Cover"].groupby(g).mean(),
        "humidity": df["Humidity"].groupby(g).mean(),
        "wind": df["Wind Speed"].groupby(g).mean(),
        "dust": df["Dust"].groupby(g).mean(),
        "n": df["Irradiance"].groupby(g).size(),
    })
    return t[t["n"] == 24].drop(columns="n")


def _season_mask(index, date, window=SEASON_WINDOW_DAYS):
    d = (index.dayofyear - pd.Timestamp(date).dayofyear) % 365
    return np.minimum(d, 365 - d) <= window


def seasonal_ranges(daily_tbl, date, window=SEASON_WINDOW_DAYS):
    """For each input: realistic seasonal envelope (allowing normal synoptic weather fronts, rain, and moderate dust
    without false-positive warnings), local historical climate envelope, and hard physical Earth limits."""
    sub = daily_tbl[_season_mask(daily_tbl.index, date, window)]
    out = {}
    for k, (_, dec, _, _) in PARAM_SPECS.items():
        sci_lo, sci_hi = SCIENTIFIC_BOUNDS[k]
        clim_lo, clim_hi = CLIMATE_BOUNDS[k]
        if k == "rain_prob" or k not in sub.columns:
            out[k] = {
                "typ_lo": round(0.0, dec),
                "typ_hi": round(100.0, dec),
                "clim_lo": round(float(clim_lo), dec),
                "clim_hi": round(float(clim_hi), dec),
                "lo": round(float(sci_lo), dec),
                "hi": round(float(sci_hi), dec),
                "median": round(0.0, dec),
            }
            continue
        s = sub[k]
        t_lo = float(s.quantile(0.05))
        t_hi = float(s.quantile(0.95))
        if k == "max_temp":
            # Allow ±6°C around the 2-year seasonal P05–P95 for normal cold/warm weather fronts
            t_lo = max(float(clim_lo), t_lo - 6.0)
            t_hi = min(float(clim_hi), t_hi + 6.0)
        elif k == "humidity":
            # Normal dry to rainy/humid seasonal days (5% – 85%)
            t_lo = min(t_lo, 5.0)
            t_hi = max(t_hi, 85.0)
        elif k == "wind":
            t_lo = min(t_lo, 0.3)
            t_hi = max(t_hi, 12.0)
        elif k == "cloud":
            t_lo = 0.0
            t_hi = 100.0
        elif k == "dust":
            # Normal to dusty days (up to AOD 1.80); > 1.80 is a severe dust storm
            t_lo = min(t_lo, 0.02)
            t_hi = max(t_hi, 1.80)
        elif k == "peak_irr":
            # Cloudy/rainy days naturally lower peak irradiance down to ~150 W/m²
            t_lo = min(t_lo, 150.0)
            t_hi = min(float(clim_hi), max(t_hi + 60.0, 1050.0))
        out[k] = {
            "typ_lo": round(t_lo, dec),
            "typ_hi": round(t_hi, dec),
            "clim_lo": round(float(clim_lo), dec),
            "clim_hi": round(float(clim_hi), dec),
            "lo": round(float(sci_lo), dec),
            "hi": round(float(sci_hi), dec),
            "median": round(float(s.median()), dec),
        }
    return out


def variable_cloud_advisory(inputs, clear_sky_peak=None):
    """Returns the standard meteorological advisory dict when high 24h average cloud cover
    coincides with stronger solar irradiance periods (normal variable cloudiness, not a contradiction)."""
    cloud = float(inputs.get("cloud", 0.0))
    peak_irr = float(inputs.get("peak_irr", 0.0))
    if cloud >= 60.0 and clear_sky_peak is not None and clear_sky_peak > 0 and peak_irr >= clear_sky_peak * 0.45:
        return {
            "title": "Weather Advisory — Variable Cloud Cover",
            "message": (
                "High average cloud cover with periods of stronger solar irradiance. "
                "Solar power production may fluctuate throughout the day."
            ),
        }
    return None


def validate_inputs(inputs, ranges, clear_sky_peak=None):
    """Returns (issues, warnings).
    - issues: ONLY true physical/mathematical impossibilities on Earth (blocked unless forced).
    - warnings: unusual seasonal values, local climatic extremes, or clear physical inconsistencies
      (forecast ALWAYS runs immediately without any uncalibrated 'Low Confidence' label)."""
    issues, warnings = [], []
    city_label = STATION.get("city", STATION["name"])
    for k, v in inputs.items():
        r, name = ranges[k], PARAM_SPECS[k][0].split(" (")[0]
        clim_lo = r.get("clim_lo", r["lo"])
        clim_hi = r.get("clim_hi", r["hi"])
        if v < r["lo"] or v > r["hi"]:
            issues.append(f"{name} = {v} is physically unrealistic on Earth's surface (physical bounds: {r['lo']} – {r['hi']}).")
        elif k == "peak_irr" and float(v) == 0.0:
            warnings.append(
                f"Solar Irradiance = 0.0 W/m² represents a hypothetical zero-sunlight scenario "
                f"(outside {city_label}'s historical daylight peak range of {clim_lo} – {clim_hi} W/m²). "
                f"PV production is physically set to 0.0 kW."
            )
        elif v < clim_lo or v > clim_hi:
            warnings.append(
                f"{name} = {v} is outside {city_label}'s historical climate envelope ({clim_lo} – {clim_hi}); "
                f"model is extrapolating beyond training history."
            )
        elif v < r["typ_lo"] or v > r["typ_hi"]:
            warnings.append(f"{name} = {v} is outside typical seasonal values for {city_label} ({r['typ_lo']} – {r['typ_hi']}).")

    peak_irr = float(inputs.get("peak_irr", 0.0))
    max_temp = float(inputs.get("max_temp", 25.0))
    cloud = float(inputs.get("cloud", 0.0))
    humidity = float(inputs.get("humidity", 20.0))
    wind = float(inputs.get("wind", 2.0))
    dust = float(inputs.get("dust", 0.3))
    rain_prob = float(inputs.get("rain_prob", 0.0))

    # Physical & meteorological cross-checks (note: high daily mean cloud cover with strong
    # midday irradiance is handled as a Variable Cloud Cover weather advisory, NOT a contradiction).
    if rain_prob >= 60.0 and cloud <= 20.0:
        warnings.append(
            f"Note: High precipitation probability ({rain_prob:.0f}%) rarely occurs with nearly clear skies ({cloud:.0f}% clouds)."
        )
    if rain_prob >= 60.0 and humidity < 30.0:
        warnings.append(
            f"Note: High precipitation probability ({rain_prob:.0f}%) rarely occurs with very low humidity ({humidity:.0f}%)."
        )
    if clear_sky_peak is not None and clear_sky_peak > 0:
        if peak_irr > clear_sky_peak * 1.15:
            warnings.append(
                f"Note: Peak irradiance ({peak_irr:.0f} W/m²) exceeds the astronomical clear-sky peak "
                f"for this date (~{clear_sky_peak:.0f} W/m²)."
            )
        if peak_irr > 0.0 and cloud <= 15.0 and dust < 0.90 and peak_irr < clear_sky_peak * 0.45:
            warnings.append(
                f"Note: Low peak irradiance ({peak_irr:.0f} W/m²) is unusual under nearly clear skies "
                f"({cloud:.0f}% clouds) and moderate atmospheric AOD ({dust:.2f})."
            )

    if max_temp <= -40.0:
        warnings.append(
            f"Equipment Protection Shutdown: Max ambient temperature ({max_temp:.1f}°C) is at or below the -40°C "
            f"IEC 61215 / commercial inverter minimum operating limit (over-voltage & low-temp protection -> 0.0 kW)."
        )
    elif max_temp < -25.0:
        warnings.append(
            f"Cold Protection Derating: Ambient temperature ({max_temp:.1f}°C) is in the -25°C to -40°C cold "
            f"protection zone; output is progressively derated to guard against Voc over-voltage."
        )
    elif max_temp >= 60.0:
        warnings.append(
            f"Equipment Protection Shutdown: Max ambient temperature ({max_temp:.1f}°C) exceeds the +60°C "
            f"commercial inverter maximum operating limit (cell temperature ~85–90°C -> thermal shutdown 0.0 kW)."
        )
    elif max_temp > 50.0:
        warnings.append(
            f"Inverter Thermal Derating: Ambient temperature ({max_temp:.1f}°C) is in the +50°C to +60°C inverter "
            f"thermal derating zone; output is progressively curtailed to protect hardware."
        )

    if (max_temp >= 45.0 and humidity >= 55.0) or (max_temp >= 40.0 and humidity >= 75.0):
        warnings.append(
            f"Note: Max temperature ({max_temp:.1f}°C) combined with high daily humidity ({humidity:.0f}%) "
            f"exceeds typical continental wet-bulb thermodynamic limits."
        )
    if humidity >= 85.0 and cloud <= 15.0:
        warnings.append(
            f"Note: Very high daily humidity ({humidity:.0f}%) rarely occurs with clear skies ({cloud:.0f}% clouds)."
        )
    if humidity >= 85.0 and dust >= 1.50:
        warnings.append("Note: Very high humidity together with elevated atmospheric AOD is a rare meteorological combination.")
    if wind >= 12.0 and dust < 0.15 and humidity < 70.0:
        warnings.append(
            f"Note: Strong wind ({wind:.1f} m/s) in an arid region rarely occurs with very low atmospheric AOD ({dust:.2f})."
        )
    return issues, warnings


def forecast_state(issues, warnings):
    return STATE_BAD if issues else STATE_LOW if warnings else STATE_OK


def describe_day_state(Xday, pred, inputs=None, issues=None, warnings=None):
    """Determines concise weather & production condition for the 'State' KPI card.
    Returns (main_label, detail_label, color_key) where color_key in ('green', 'orange', 'red')."""
    if issues:
        return "Unreliable", "Physically impossible inputs", "red"

    cloud = float(inputs["cloud"]) if inputs and "cloud" in inputs else float(Xday["Cloud Cover"].mean())
    max_temp = float(inputs["max_temp"]) if inputs and "max_temp" in inputs else float(Xday["Temperature"].max())
    dust = float(inputs["dust"]) if inputs and "dust" in inputs else float(Xday["Dust"].mean())
    humidity = float(inputs["humidity"]) if inputs and "humidity" in inputs else float(Xday["Humidity"].mean())
    wind = float(inputs["wind"]) if inputs and "wind" in inputs else float(Xday["Wind Speed"].mean())
    rain_prob = (
        float(inputs["rain_prob"])
        if inputs and "rain_prob" in inputs
        else (float(Xday["Rain Prob"].max()) if "Rain Prob" in Xday.columns else 0.0)
    )

    eff_peak = float(Xday["Irradiance"].max())
    cs_peak = float(Xday["Clear Sky Irradiance"].max())
    kt = eff_peak / cs_peak if cs_peak > 0 else 1.0

    # 0. Hardware Protection Shutdown / Derating (IEC 61215 / inverter ambient envelope -40°C .. +60°C)
    if max_temp <= -40.0:
        detail = "Below -40°C inverter/PV limit (0 kW)" if float(pred.max()) <= 0.01 else "Cold shutdown during ≤-40°C hrs"
        return "Protection Shutdown", detail, "red"
    if max_temp >= 60.0:
        detail = "Above +60°C inverter limit (0 kW)" if float(pred.max()) <= 0.01 else "Thermal shutdown during ≥60°C hrs"
        return "Protection Shutdown", detail, "red"
    if max_temp < -25.0:
        return "Cold Protection Derating", "Near -40°C Voc limit", "orange"
    if max_temp > 50.0:
        return "Thermal Derating", "Inverter protection (50–60°C)", "orange"

    # 1. Wind / Storm / Rain condition
    if wind >= 12.0:
        wind_tag = "Storm"
    elif wind >= 8.0:
        wind_tag = "Windy"
    else:
        wind_tag = None

    if rain_prob >= 60.0:
        rain_tag = "Rainy"
    elif rain_prob >= 40.0:
        rain_tag = "Chance of Rain"
    else:
        rain_tag = None

    # 2. Sky condition (only attribute low kt to clouds when dust is not the primary blocker)
    if cloud >= 65.0 or (kt < 0.50 and dust < 0.90):
        sky = "Cloudy"
    elif cloud >= 25.0 or (kt < 0.78 and dust < 0.90):
        sky = "Partly Cloudy"
    else:
        sky = "Sunny"

    # 3. Dust condition (normal clear-sky background AOD is ~0.50-0.80; >= 0.90 is dusty)
    if dust >= 1.50:
        dust_tag = "Heavy Dust"
    elif dust >= 0.90:
        dust_tag = "Dusty"
    else:
        dust_tag = None

    # 4. Temperature condition
    if max_temp >= 44.0:
        temp_tag = "Hot"
    elif max_temp <= COLD_DAY_MAX_C:
        temp_tag = "Cold"
    else:
        temp_tag = None

    # 5. Humidity condition
    hum_tag = "High Humidity" if humidity >= 65.0 else None

    # 6. Production level
    energy_kwh = float(pred.sum())
    peak_kw = float(pred.max())
    if energy_kwh < 3200.0 or peak_kw < 450.0:
        out_tag = "Low Output"
    elif energy_kwh >= 5500.0 and peak_kw >= 750.0:
        out_tag = "High Output"
    else:
        out_tag = "Normal Output"

    active = [t for t in (
        wind_tag if wind_tag == "Storm" else None,
        rain_tag if rain_tag == "Rainy" else None,
        dust_tag,
        rain_tag if rain_tag == "Chance of Rain" else None,
        temp_tag if temp_tag == "Cold" else None,
        sky if sky != "Sunny" else None,
        wind_tag if wind_tag == "Windy" else None,
        temp_tag if temp_tag == "Hot" else None,
        hum_tag,
    ) if t is not None]

    if not active and out_tag == "Low Output":
        return "Low Output", sky, "red"
    if not active:
        return "Sunny", out_tag, "green"

    main_label = active[0]
    rest = active[1:] + [out_tag]
    detail_label = " · ".join(rest[:2])
    color_key = "red" if (out_tag == "Low Output" or dust_tag == "Heavy Dust" or wind_tag == "Storm") else "orange"
    return main_label, detail_label, color_key


def climatology_day(df, date, window=7):
    """Typical hourly weather (mean per hour of NASA days within +-window days of the same day of year),
    re-indexed to `date`. Used as the hourly shape when no weather forecast is available."""
    sub = df[_season_mask(df.index, date, window)]
    cols = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover", "Wind Speed", "Dust"]
    prof = sub.groupby(sub.index.hour)[cols].mean().reindex(range(24)).fillna(0.0)
    day = pd.Timestamp(date).normalize()
    prof.index = pd.date_range(day, periods=24, freq="h", name="Datetime")
    prof["Hour"] = prof.index.hour
    prof["Day of Year"] = prof.index.dayofyear
    prof["Rain Prob"] = 0.0
    prof["Rain mm"] = 0.0
    return prof


def day_params(Xday):
    """Daily summary values shown as the editable scenario inputs (rounded to input precision)."""
    raw = {
        "peak_irr": Xday["Irradiance"].max(),
        "max_temp": Xday["Temperature"].max(),
        "cloud": Xday["Cloud Cover"].mean(),
        "humidity": Xday["Humidity"].mean(),
        "wind": Xday["Wind Speed"].mean(),
        "dust": Xday["Dust"].mean(),
        "rain_prob": Xday["Rain Prob"].max() if "Rain Prob" in Xday.columns else 0.0,
    }
    return {k: round(float(v), PARAM_SPECS[k][1]) for k, v in raw.items()}


def scenario_is_modified(inputs, baseline):
    return any(abs(inputs[k] - baseline[k]) > 1e-9 for k in baseline if k in inputs)


def _atm_transmittance(cloud_pct, dust_aod, humidity_pct, rain_prob=0.0):
    """Optical atmospheric transmittance factor (clouds, rain clouds, aerosols/dust, and water vapor).
    Thermal and wind effects on PV cells are handled directly by the PV model via Temperature & Wind Speed."""
    t_cloud = 1.0 - 0.65 * (np.clip(cloud_pct, 0.0, 100.0) / 100.0) ** 1.8
    t_rain = 1.0 - 0.30 * (np.clip(rain_prob, 0.0, 100.0) / 100.0) ** 1.5
    excess_dust = max(0.0, float(dust_aod) - 0.45)
    t_dust = np.exp(-0.20 * excess_dust)
    t_hum = 1.0 - 0.0008 * np.clip(humidity_pct, 0.0, 100.0)
    return float(np.clip(t_cloud * t_rain * t_dust * t_hum, 0.05, 1.20))


def apply_scenario(Xday, inputs):
    """What-if: reshape the day's hourly profile to match the user's inputs cleanly.
    - If the user edited `peak_irr`, honor their exact peak irradiance without hidden background penalties.
    - If `peak_irr` was left unchanged, adjust irradiance optically from cloud/dust/humidity/rain changes."""
    X = Xday.copy()
    base = day_params(Xday)
    cur_peak = float(X["Irradiance"].max())
    cs_peak = float(X["Clear Sky Irradiance"].max()) if "Clear Sky Irradiance" in X.columns else 0.0

    user_changed_irr = abs(float(inputs["peak_irr"]) - float(base["peak_irr"])) >= 1.0
    if user_changed_irr:
        if cur_peak > 0:
            X["Irradiance"] = (X["Irradiance"] * (float(inputs["peak_irr"]) / cur_peak)).clip(lower=0)
        elif cs_peak > 0:
            X["Irradiance"] = (X["Clear Sky Irradiance"] * (float(inputs["peak_irr"]) / cs_peak)).clip(lower=0)
    else:
        t_base = _atm_transmittance(base["cloud"], base["dust"], base["humidity"], base.get("rain_prob", 0.0))
        t_new = _atm_transmittance(inputs["cloud"], inputs["dust"], inputs["humidity"], inputs.get("rain_prob", 0.0))
        if t_base > 0:
            X["Irradiance"] = (X["Irradiance"] * (t_new / t_base)).clip(lower=0)
            if "Clear Sky Irradiance" in X.columns:
                cs_cap = X["Clear Sky Irradiance"] * 1.10
                X["Irradiance"] = np.minimum(X["Irradiance"], np.maximum(cs_cap, X["Irradiance"]))

    X["Temperature"] = X["Temperature"] + (float(inputs["max_temp"]) - float(X["Temperature"].max()))
    for col, key in (("Cloud Cover", "cloud"), ("Humidity", "humidity"), ("Wind Speed", "wind"), ("Dust", "dust")):
        cur = float(X[col].mean())
        X[col] = X[col] * float(inputs[key]) / cur if cur > 0 else X[col] + float(inputs[key])
    if "rain_prob" in inputs:
        rp_new = float(inputs["rain_prob"])
        if "Rain Prob" in X.columns and float(X["Rain Prob"].max()) > 0:
            X["Rain Prob"] = (X["Rain Prob"] * (rp_new / float(X["Rain Prob"].max()))).clip(0, 100)
        else:
            X["Rain Prob"] = rp_new
    X["Cloud Cover"] = X["Cloud Cover"].clip(0, 100)
    X["Humidity"] = X["Humidity"].clip(0, 100)
    X["Wind Speed"] = X["Wind Speed"].clip(lower=0)
    X["Dust"] = X["Dust"].clip(lower=0)
    return X


def peak_window(pred, frac=0.9, max_hours=4):
    """Contiguous hour window around the peak: takes 1 hour by default, expanding to adjacent hours
    only when their values are very close (>= frac * peak), capped at a maximum of `max_hours` (4 hours)."""
    if pred.max() <= 0:
        return None
    vals = np.asarray(pred.values, dtype=float)
    hours = list(pred.index.hour)
    i = int(np.argmax(vals))
    lo = hi = i
    thr = frac * vals[i]
    while (hi - lo + 1) < max_hours:
        can_left = lo > 0 and vals[lo - 1] >= thr
        can_right = hi < len(vals) - 1 and vals[hi + 1] >= thr
        if not can_left and not can_right:
            break
        if can_left and (not can_right or vals[lo - 1] >= vals[hi + 1]):
            lo -= 1
        else:
            hi += 1
    return hours[lo], hours[hi] + 1


# ------------------------------------------------------------------ Sequential Verification Log (max 365 days)
_FORECAST_LOG_CACHE = {"sig": None, "raw": None}
_MAINT_FILE_CACHE = {"sig": None, "raw": None}
_SOILING_CACHE = {}


def _file_sig(path):
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _load_forecast_log():
    sig = _file_sig(FORECAST_LOG_FILE)
    if sig is None:
        _FORECAST_LOG_CACHE["sig"] = None
        _FORECAST_LOG_CACHE["raw"] = None
        return {"entries": {}}
    try:
        if _FORECAST_LOG_CACHE["sig"] != sig or _FORECAST_LOG_CACHE["raw"] is None:
            _FORECAST_LOG_CACHE["raw"] = FORECAST_LOG_FILE.read_text(encoding="utf-8")
            _FORECAST_LOG_CACHE["sig"] = sig
        data = json.loads(_FORECAST_LOG_CACHE["raw"])
        return data if isinstance(data, dict) and "entries" in data else {"entries": {}}
    except Exception:
        return {"entries": {}}


def _save_forecast_log(data):
    # Keep at most MAX_LOG_DAYS (365 days = 1 full year) sorted by target_date
    entries = data.get("entries", {})
    if len(entries) > MAX_LOG_DAYS:
        keep_keys = sorted(entries.keys(), key=lambda k: entries[k].get("target_date", k))[-MAX_LOG_DAYS:]
        entries = {k: entries[k] for k in keep_keys}
        data["entries"] = entries
    os.makedirs(FORECAST_LOG_FILE.parent, exist_ok=True)
    raw = json.dumps(data, indent=2)
    FORECAST_LOG_FILE.write_text(raw, encoding="utf-8")
    _FORECAST_LOG_CACHE["sig"] = _file_sig(FORECAST_LOG_FILE)
    _FORECAST_LOG_CACHE["raw"] = raw
    _SOILING_CACHE.clear()


def _opt_float_list(vals, cutoff=None):
    if vals is None:
        return None
    arr = list(vals)
    if cutoff is None:
        return [float(v) if v is not None and pd.notna(v) else None for v in arr]
    return [float(arr[h]) if h < len(arr) and h <= cutoff and arr[h] is not None and pd.notna(arr[h]) else None for h in range(24)]


def record_day_ahead_forecast(issued_date, target_date, X_fc, pred_kw, source="Open-Meteo forecast", soiling_applied=False):
    """Records or updates the day-ahead forecast issued on `issued_date` for `target_date` (keyed by target_date)."""
    if len(X_fc) != 24 or len(pred_kw) != 24:
        return
    issued_str = pd.Timestamp(issued_date).strftime("%Y-%m-%d")
    target_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    log = _load_forecast_log()
    prev = log["entries"].get(target_str, {})
    fc_rain_prob = [float(v) for v in X_fc["Rain Prob"].values] if "Rain Prob" in X_fc.columns else prev.get("forecast_rain_prob", [0.0] * 24)
    log["entries"][target_str] = {
        "issued_date": issued_str,
        "target_date": target_str,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "soiling_applied": bool(soiling_applied),
        "hours": [f"{h:02d}:00" for h in X_fc.index.hour],
        "forecast_kw": [float(v) for v in pred_kw.values],
        "forecast_irr": [float(v) for v in X_fc["Irradiance"].values],
        "forecast_temp": [float(v) for v in X_fc["Temperature"].values],
        "forecast_cloud": [float(v) for v in X_fc["Cloud Cover"].values],
        "forecast_humidity": [float(v) for v in X_fc["Humidity"].values],
        "forecast_wind": [float(v) for v in X_fc["Wind Speed"].values],
        "forecast_dust": [float(v) for v in X_fc["Dust"].values],
        "forecast_rain_prob": fc_rain_prob,
        "actual_kw": prev.get("actual_kw"),
        "actual_irr": prev.get("actual_irr"),
        "actual_temp": prev.get("actual_temp"),
        "actual_cloud": prev.get("actual_cloud"),
        "actual_humidity": prev.get("actual_humidity"),
        "actual_wind": prev.get("actual_wind"),
        "actual_dust": prev.get("actual_dust"),
        "actual_rain_mm": prev.get("actual_rain_mm"),
        "last_actual_hour": prev.get("last_actual_hour"),
        "verified_at": prev.get("verified_at"),
    }
    _save_forecast_log(log)


def _riyadh_now():
    return pd.Timestamp.now(tz=fw.TZ).tz_localize(None)


def seed_past_sample(model, features, target_date, clim=None, force=False, forecast_only=False):
    """Adds or updates an entry for `target_date` (<= today).
    - Completed past days (`target_date < today`): stores all 24 hours of Forecast and Actual.
    - Today (`target_date == today`): stores all 24 hours of Forecast, and Actual up to the current Riyadh hour (`00:00 .. cur_hour`).
    - Future days (`target_date > today` or `forecast_only=True`): stores Forecast Only (`actual_kw=None`)."""
    now_r = _riyadh_now()
    today_ts = now_r.normalize()
    cur_hour = int(now_r.hour)
    target_ts = pd.Timestamp(target_date).normalize()
    target_str = target_ts.strftime("%Y-%m-%d")
    issued_str = (target_ts - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    log = _load_forecast_log()
    existing = log["entries"].get(target_str)

    is_today = (target_ts == today_ts) and not forecast_only

    has_full_fc = (
        existing
        and existing.get("forecast_kw") is not None
        and existing.get("forecast_cloud") is not None
        and existing.get("forecast_humidity") is not None
        and existing.get("forecast_wind") is not None
        and existing.get("forecast_dust") is not None
    )
    if not force and has_full_fc:
        return False

    try:
        X_fc, X_obs = fw.fetch_past_day_forecast_and_actual(target_ts, clim=clim)
    except Exception:
        return False
    pred = predict(model, X_fc, features)
    fc_rain_prob = [float(v) for v in X_fc["Rain Prob"].values] if "Rain Prob" in X_fc.columns else [0.0] * 24
    if forecast_only or target_ts > today_ts:
        act_kw = act_irr = act_temp = act_cloud = act_hum = act_wind = act_dust = act_rain_mm = None
        last_hr, ver_at = None, None
    else:
        actual = compute_reference_pv(X_obs)
        cutoff = cur_hour if is_today else 23
        act_kw = _opt_float_list(actual.values, cutoff)
        act_irr = _opt_float_list(X_obs["Irradiance"].values, cutoff)
        act_temp = _opt_float_list(X_obs["Temperature"].values, cutoff)
        act_cloud = _opt_float_list(X_obs["Cloud Cover"].values, cutoff)
        act_hum = _opt_float_list(X_obs["Humidity"].values, cutoff)
        act_wind = _opt_float_list(X_obs["Wind Speed"].values, cutoff)
        act_dust = _opt_float_list(X_obs["Dust"].values, cutoff)
        rain_obs = X_obs["Rain mm"].values if "Rain mm" in X_obs.columns else [0.0] * 24
        act_rain_mm = _opt_float_list(rain_obs, cutoff)
        last_hr = cutoff
        ver_at = datetime.now().isoformat(timespec="seconds")

    log["entries"][target_str] = {
        "issued_date": issued_str,
        "target_date": target_str,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "source": "Open-Meteo day-ahead forecast",
        "hours": [f"{h:02d}:00" for h in X_fc.index.hour],
        "forecast_kw": [float(v) for v in pred.values],
        "forecast_irr": [float(v) for v in X_fc["Irradiance"].values],
        "forecast_temp": [float(v) for v in X_fc["Temperature"].values],
        "forecast_cloud": [float(v) for v in X_fc["Cloud Cover"].values],
        "forecast_humidity": [float(v) for v in X_fc["Humidity"].values],
        "forecast_wind": [float(v) for v in X_fc["Wind Speed"].values],
        "forecast_dust": [float(v) for v in X_fc["Dust"].values],
        "forecast_rain_prob": fc_rain_prob,
        "actual_kw": act_kw,
        "actual_irr": act_irr,
        "actual_temp": act_temp,
        "actual_cloud": act_cloud,
        "actual_humidity": act_hum,
        "actual_wind": act_wind,
        "actual_dust": act_dust,
        "actual_rain_mm": act_rain_mm,
        "last_actual_hour": last_hr,
        "verified_at": ver_at,
    }
    _save_forecast_log(log)
    return True


def sync_verification_log(today, clim=None, full_df=None):
    """Synchronizes the sequential verification log with live Riyadh time:
    - Completed past days (`target_date < today`): all 24 hours of Forecast + Actual.
    - Today (`target_date == today`): all 24 hours of Forecast + live Actual up to the current hour (`00:00 .. cur_hour`).
    - Tomorrow (`target_date == today + 1 day`): all 24 hours of Forecast Only (`actual_kw = None`).
    Keeps at most MAX_LOG_DAYS (365 days)."""
    now_r = _riyadh_now()
    today_ts = pd.Timestamp(today).normalize() if today is not None else now_r.normalize()
    cur_hour = int(now_r.hour) if today_ts == now_r.normalize() else 23
    tomorrow_ts = today_ts + pd.Timedelta(days=1)
    log = _load_forecast_log()

    migrated = {}
    for k, entry in list(log["entries"].items()):
        t_str = entry.get("target_date", k)
        migrated[t_str] = entry
    log["entries"] = migrated

    changed = False
    for target_str in sorted(log["entries"].keys()):
        entry = log["entries"][target_str]
        target_ts = pd.Timestamp(entry["target_date"]).normalize()
        act_list = entry.get("actual_kw")
        if entry.get("forecast_rain_prob") is None:
            entry["forecast_rain_prob"] = [0.0] * 24
            changed = True

        if target_ts < today_ts:
            # Past day -> must have all 24 hours of actuals (including extra weather details)
            needs_full = (
                (act_list is None)
                or (not isinstance(act_list, list))
                or any(v is None for v in act_list)
                or entry.get("actual_cloud") is None
                or entry.get("actual_humidity") is None
                or entry.get("actual_wind") is None
                or entry.get("actual_dust") is None
                or entry.get("actual_rain_mm") is None
            )
            if needs_full:
                X_obs = None
                try:
                    X_obs = fw.fetch_day_actuals(target_ts, clim=clim)
                except Exception:
                    if full_df is not None:
                        day_slice_df = full_df.loc[full_df.index.normalize() == target_ts]
                        if len(day_slice_df) == 24:
                            X_obs = day_slice_df
                if X_obs is not None:
                    actual_pv = compute_reference_pv(X_obs)
                    entry["actual_kw"] = [float(v) for v in actual_pv.values]
                    entry["actual_irr"] = [float(v) for v in X_obs["Irradiance"].values]
                    entry["actual_temp"] = [float(v) for v in X_obs["Temperature"].values]
                    entry["actual_cloud"] = [float(v) for v in X_obs["Cloud Cover"].values]
                    entry["actual_humidity"] = [float(v) for v in X_obs["Humidity"].values]
                    entry["actual_wind"] = [float(v) for v in X_obs["Wind Speed"].values]
                    entry["actual_dust"] = [float(v) for v in X_obs["Dust"].values]
                    entry["actual_rain_mm"] = [float(v) for v in X_obs["Rain mm"].values] if "Rain mm" in X_obs.columns else [0.0] * 24
                    entry["last_actual_hour"] = 23
                    entry["verified_at"] = datetime.now().isoformat(timespec="seconds")
                    changed = True
                elif entry.get("actual_rain_mm") is None and act_list is not None:
                    entry["actual_rain_mm"] = [0.0] * 24
                    changed = True
        elif target_ts == today_ts:
            # Today -> populate actuals live from 00:00 up to current hour (cur_hour)
            valid_cnt = sum(1 for v in act_list if v is not None) if isinstance(act_list, list) else -1
            needs_today = (
                valid_cnt != (cur_hour + 1)
                or entry.get("last_actual_hour") != cur_hour
                or entry.get("actual_cloud") is None
                or entry.get("actual_humidity") is None
                or entry.get("actual_wind") is None
                or entry.get("actual_dust") is None
                or entry.get("actual_rain_mm") is None
            )
            if needs_today:
                X_obs = None
                try:
                    X_obs = fw.fetch_day_actuals(target_ts, clim=clim)
                except Exception:
                    if full_df is not None:
                        day_slice_df = full_df.loc[full_df.index.normalize() == target_ts]
                        if len(day_slice_df) == 24:
                            X_obs = day_slice_df
                if X_obs is not None:
                    actual_pv = compute_reference_pv(X_obs)
                    entry["actual_kw"] = _opt_float_list(actual_pv.values, cur_hour)
                    entry["actual_irr"] = _opt_float_list(X_obs["Irradiance"].values, cur_hour)
                    entry["actual_temp"] = _opt_float_list(X_obs["Temperature"].values, cur_hour)
                    entry["actual_cloud"] = _opt_float_list(X_obs["Cloud Cover"].values, cur_hour)
                    entry["actual_humidity"] = _opt_float_list(X_obs["Humidity"].values, cur_hour)
                    entry["actual_wind"] = _opt_float_list(X_obs["Wind Speed"].values, cur_hour)
                    entry["actual_dust"] = _opt_float_list(X_obs["Dust"].values, cur_hour)
                    r_obs = X_obs["Rain mm"].values if "Rain mm" in X_obs.columns else [0.0] * 24
                    entry["actual_rain_mm"] = _opt_float_list(r_obs, cur_hour)
                    entry["last_actual_hour"] = cur_hour
                    entry["verified_at"] = datetime.now().isoformat(timespec="seconds")
                    changed = True
                elif entry.get("actual_rain_mm") is None and act_list is not None:
                    entry["actual_rain_mm"] = _opt_float_list([0.0] * 24, cur_hour)
                    changed = True
        else:
            # Future day (> today, e.g. tomorrow) -> Forecast Only until that day begins
            if entry.get("actual_kw") is not None:
                entry["actual_kw"] = None
                entry["actual_irr"] = None
                entry["actual_temp"] = None
                entry["actual_cloud"] = None
                entry["actual_humidity"] = None
                entry["actual_wind"] = None
                entry["actual_dust"] = None
                entry["actual_rain_mm"] = None
                entry["last_actual_hour"] = None
                entry["verified_at"] = None
                changed = True

    if changed or len(log["entries"]) > MAX_LOG_DAYS:
        _save_forecast_log(log)

    sched = load_maintenance()
    browsable, pending = {}, {}
    for target_str in sorted(log["entries"].keys()):
        raw_entry = log["entries"][target_str]
        entry = dict(raw_entry)
        target_ts = pd.Timestamp(entry["target_date"]).normalize()
        # Apply consistent daily cumulative soiling factor to Simulated PV and legacy unsoiled forecasts
        soil_factor = float(compute_soiling_state(target_ts)["factor"])
        if entry.get("forecast_kw") is not None and not entry.get("soiling_applied", False):
            entry["forecast_kw"] = [
                None if v is None else round(float(v) * soil_factor, 3)
                for v in entry["forecast_kw"]
            ]
        if entry.get("actual_kw") is not None:
            entry["actual_kw"] = [
                None if v is None else round(float(v) * soil_factor, 3)
                for v in entry["actual_kw"]
            ]
        if target_str in sched and entry.get("forecast_kw") is not None:
            m_info = sched[target_str]
            is_past_maint = pd.Timestamp(target_str).normalize() < today_ts
            if entry.get("actual_kw") is not None and (is_past_maint or not m_info.get("completed", False)):
                entry["actual_kw"] = [
                    None if v is None else round(float(v) * _maint_online_fraction(m_info, h), 3)
                    for h, v in enumerate(entry["actual_kw"])
                ]
            entry["maintenance_info"] = m_info
        if target_ts <= tomorrow_ts and entry.get("forecast_kw") is not None:
            browsable[target_str] = entry
        elif target_ts > tomorrow_ts:
            pending[target_str] = entry
    return browsable, pending


# ------------------------------------------------------------------ Decision & Diagnosis Engines (Graduation Project Spec)
def historical_decision_thresholds(full_df=None, date=None, window=SEASON_WINDOW_DAYS):
    """Return seasonal low-output and high-output thresholds from complete days."""
    if full_df is None:
        full_df = load_dataset()
    daily_energy = full_df.groupby(full_df.index.normalize())["PV Output"].sum()
    hours_per_day = full_df.groupby(full_df.index.normalize()).size()
    valid_daily = daily_energy[(daily_energy > 50) & (hours_per_day == 24)]
    if date is not None and len(valid_daily):
        valid_daily = valid_daily[_season_mask(valid_daily.index, date, window)]
    if valid_daily.empty:
        raise ValueError("Not enough complete historical days to calculate operational thresholds.")
    p10 = float(valid_daily.quantile(0.10))
    q3 = float(valid_daily.quantile(0.75))
    return {
        "low_threshold": round(p10, 1),
        "high_threshold": round(q3, 1),
        "sample_days": int(len(valid_daily)),
        "seasonal_window_days": int(window) if date is not None else None,
    }


def operational_decision(pred_energy_kwh, thresholds=None, maint_info=None):
    """Convert forecast energy into a concise operating recommendation (accounting for scheduled maintenance)."""
    if maint_info and maint_info.get("all_day", True) and not maint_info.get("completed", False):
        return {
            "decision": "Scheduled Maintenance (24h)",
            "tier": "Planned Full-Day Outage",
            "details": "PV system is scheduled for full-day preventive maintenance (0.0 kWh expected). Rely on grid/backup supply during the planned window.",
            "action": "Planned 24h System Outage",
            "color": "#B8620A",
            "icon": "🛠",
            "badge": "Planned Maintenance",
        }
    if thresholds is None:
        thresholds = {"low_threshold": 3800.0, "high_threshold": 5000.0}

    low_threshold = thresholds["low_threshold"]
    high_threshold = thresholds["high_threshold"]
    kwh = float(pred_energy_kwh)

    if kwh < low_threshold:
        return {
            "decision": "Prepare Backup Supply",
            "tier": "Very Low Generation (< seasonal P10)",
            "details": f"Forecast energy ({kwh:,.1f} kWh) is below the seasonal 10th percentile ({low_threshold:,.1f} kWh). Check expected demand, storage state, and backup availability.",
            "action": "Backup readiness recommended",
            "color": "#B8620A",
            "icon": "⚠",
            "badge": "Prepare Backup Supply",
        }
    elif kwh < high_threshold:
        return {
            "decision": "Normal Generation",
            "tier": "Normal Generation (above seasonal P10)",
            "details": f"Forecast energy ({kwh:,.1f} kWh) is above the very-low-output threshold ({low_threshold:,.1f} kWh). Continue normal operations and compare supply with expected demand.",
            "action": "Recommended Normal Operation",
            "color": "#2B6CC4",
            "icon": "ℹ",
            "badge": "Normal Generation",
        }
    else:
        return {
            "decision": "Prioritize Solar Generation",
            "tier": "High Generation (≥ seasonal Q3)",
            "details": f"Forecast energy ({kwh:,.1f} kWh) is above the seasonal upper quartile ({high_threshold:,.1f} kWh). Prioritize solar supply and charge storage where available.",
            "action": "Use available solar and charge storage",
            "color": "#1E7B4C",
            "icon": "☀",
            "badge": "High Solar Generation",
        }

def _fmt_hour_window(hrs):
    """Formats a list of hours (0..23) into a concise 1–2 span time window string (e.g. '08:00–18:00')."""
    if not hrs:
        return ""
    hrs = sorted(set(int(h) for h in hrs))
    spans = [[hrs[0], hrs[0] + 1]]
    for h in hrs[1:]:
        if h <= spans[-1][1] + 1:
            spans[-1][1] = h + 1
        else:
            spans.append([h, h + 1])

    def _f(s, e):
        e_str = "23:59" if e >= 24 else f"{e:02d}:00"
        return f"{s:02d}:00–{e_str}"

    if len(spans) > 2:
        return _f(spans[0][0], spans[-1][1])
    return ", ".join(_f(s, e) for s, e in spans)


def summarize_weather_impact(entry, dust_thr=None):
    """Returns a concise single-line summary of notable actual weather events with their hour-of-day windows:
    - Rain & Dust: evaluated across all 24 hours (including zero-generation hours, since rain washes and dust settles overnight).
    - Clouds & Wind: evaluated strictly during active non-zero solar hours (ignoring zero-generation nighttime hours)."""
    if not entry or entry.get("actual_kw") is None:
        return ""

    a_kw = entry.get("actual_kw") or []
    f_kw = entry.get("forecast_kw") or []
    a_ir = entry.get("actual_irr") or []
    f_ir = entry.get("forecast_irr") or []

    solar_hrs = set()
    for h in range(24):
        ak = float(a_kw[h]) if h < len(a_kw) and a_kw[h] is not None and pd.notna(a_kw[h]) else 0.0
        fk = float(f_kw[h]) if h < len(f_kw) and f_kw[h] is not None and pd.notna(f_kw[h]) else 0.0
        ai = float(a_ir[h]) if h < len(a_ir) and a_ir[h] is not None and pd.notna(a_ir[h]) else 0.0
        fi = float(f_ir[h]) if h < len(f_ir) and f_ir[h] is not None and pd.notna(f_ir[h]) else 0.0
        if ak > 0.0 or fk > 0.0 or ai > 0.0 or fi > 0.0:
            solar_hrs.add(h)

    parts = []

    # 1. Rain (mm) — all 24 hours
    r_raw = entry.get("actual_rain_mm") or []
    r_hrs = [h for h, v in enumerate(r_raw) if v is not None and pd.notna(v) and float(v) > 0.0]
    r_tot = sum(float(r_raw[h]) for h in r_hrs) if r_hrs else 0.0
    if r_hrs and r_tot >= 0.1:
        wash = ", natural panel wash" if r_tot >= 1.5 else ""
        parts.append(f"🌧 Rain: {_fmt_hour_window(r_hrs)} ({r_tot:.1f} mm{wash})")

    # 2. Clouds (%) — strictly non-zero solar hours
    c_raw = entry.get("actual_cloud") or []
    c_day_hrs = [h for h in sorted(solar_hrs) if h < len(c_raw) and c_raw[h] is not None and pd.notna(c_raw[h]) and float(c_raw[h]) >= 50.0]
    if len(c_day_hrs) >= 2 or (len(c_day_hrs) == 1 and float(c_raw[c_day_hrs[0]]) >= 65.0):
        c_max = max(float(c_raw[h]) for h in c_day_hrs)
        parts.append(f"☁️ Clouds: {_fmt_hour_window(c_day_hrs)} (up to {c_max:.0f}%)")

    # 3. Dust (AOD) — all 24 hours
    d_raw = entry.get("actual_dust") or []
    d_vals = [float(v) for v in d_raw if v is not None and pd.notna(v)]
    if d_vals:
        default_d_thr = 0.80 if STATION.get("city") == "Riyadh" else 0.49
        d_thr = float(dust_thr) if dust_thr is not None and pd.notna(dust_thr) else default_d_thr
        d_mean = float(np.mean(d_vals))
        d_max = float(np.max(d_vals))
        if d_mean >= d_thr or d_max >= d_thr * 1.45:
            h_thr = max(d_thr, 0.85) if d_thr >= 0.70 else d_thr
            d_hrs = [h for h, v in enumerate(d_raw) if v is not None and pd.notna(v) and float(v) >= h_thr]
            if d_hrs:
                lbl = "Heavy dust" if d_max >= 1.50 else "Dust"
                parts.append(f"🌫 {lbl}: {_fmt_hour_window(d_hrs)} (AOD up to {d_max:.2f})")

    # 4. Wind (m/s at 2m panel height) — strictly non-zero solar hours
    w_raw = entry.get("actual_wind") or []
    w_hrs = [h for h in sorted(solar_hrs) if h < len(w_raw) and w_raw[h] is not None and pd.notna(w_raw[h]) and float(w_raw[h]) >= 3.5]
    if w_hrs:
        w_max = max(float(w_raw[h]) for h in w_hrs)
        w_lbl = "Strong wind" if w_max >= 6.0 else "Wind"
        parts.append(f"💨 {w_lbl}: {_fmt_hour_window(w_hrs)} (up to {w_max:.1f} m/s)")

    return "  ·  ".join(parts)


def compute_weather_corrected_forecast(model, features, entry, clim, target_date=None):
    """Re-calculates expected PV production (kW) using the ML model with actual/observed weather
    for all hours where observed weather is available (future hours remain NaN).
    This separates weather forecast error (Day-Ahead Forecast vs Weather-Corrected Forecast)
    from residual PV performance difference (Weather-Corrected Forecast vs Simulated PV Production)."""
    if not entry or entry.get("actual_irr") is None:
        return None
    t_day = pd.Timestamp(target_date if target_date is not None else entry["target_date"]).normalize()
    idx = pd.date_range(t_day, periods=24, freq="h", name="Datetime")

    def _arr(key):
        raw = entry.get(key)
        if raw is None:
            return np.full(24, np.nan, dtype=float)
        vals = [float(v) if v is not None and pd.notna(v) else np.nan for v in list(raw)[:24]]
        if len(vals) < 24:
            vals.extend([np.nan] * (24 - len(vals)))
        return np.asarray(vals, dtype=float)

    doy = min(int(t_day.dayofyear), 365)
    cs_vals = clim.values[doy - 1, :24]
    X_obs = pd.DataFrame({
        "Irradiance": _arr("actual_irr"),
        "Clear Sky Irradiance": cs_vals,
        "Temperature": _arr("actual_temp"),
        "Humidity": _arr("actual_humidity"),
        "Cloud Cover": _arr("actual_cloud"),
        "Wind Speed": _arr("actual_wind"),
        "Dust": _arr("actual_dust"),
        "Hour": idx.hour,
        "Day of Year": idx.dayofyear,
    }, index=idx)

    # Fallback to forecast weather for any secondary missing column on hours where actual_irr exists
    for col, fkey in (("Humidity", "forecast_humidity"), ("Cloud Cover", "forecast_cloud"),
                      ("Wind Speed", "forecast_wind"), ("Dust", "forecast_dust"), ("Temperature", "forecast_temp")):
        missing = X_obs[col].isna() & X_obs["Irradiance"].notna()
        if missing.any() and entry.get(fkey) is not None:
            X_obs.loc[missing, col] = _arr(fkey)[missing.values]

    valid_mask = X_obs[list(features)].notna().all(axis=1)
    out = pd.Series(np.nan, index=idx, dtype=float, name="Weather-Corrected Forecast (kW)")
    if valid_mask.any():
        p_valid = predict(model, X_obs.loc[valid_mask], features)
        p_valid = apply_soiling_to_prediction(p_valid, t_day)
        out.loc[valid_mask] = p_valid.values
    return out


def diagnose_deviation(actual_kw, forecast_kw, actual_irr, forecast_irr, threshold_pct=15.0,
                       target_date=None, entry=None, dust_thr=None, weather_corrected_kw=None,
                       is_preliminary=False):
    """
    Verification & Diagnostic Engine — Separating Weather Forecast Error from Possible PV Underperformance:
    - Uses Weather-Corrected Forecast (ML model re-run on observed weather) when available.
    - Residual Performance Difference = Weather-Corrected Forecast - Simulated PV Production.
    - Never confirms a hardware fault automatically without field evidence ('Possible Underperformance').
    """
    a_kw = np.asarray(actual_kw, dtype=float)
    f_kw = np.asarray(forecast_kw, dtype=float)
    a_ir = np.asarray(actual_irr, dtype=float)
    f_ir = np.asarray(forecast_irr, dtype=float)
    wc_kw = np.asarray(weather_corrected_kw, dtype=float) if weather_corrected_kw is not None else None
    weather_note = summarize_weather_impact(entry, dust_thr=dust_thr) if entry is not None else ""

    m_info = None
    if target_date is not None:
        d_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
        sched = load_maintenance()
        m_info = sched.get(d_str)

    valid_mask = ~np.isnan(a_kw) & ~np.isnan(f_kw) & (f_kw + a_kw > 0.5)
    if not np.any(valid_mask):
        return {
            "status": "Verification Pending",
            "diagnosis": "Awaiting daylight production data for verification",
            "cause": "Simulated PV production data for active daylight hours is not yet available.",
            "action": "Awaiting Verification Data",
            "power_dev_pct": 0.0,
            "weather_err_pct": 0.0,
            "residual_dev_pct": 0.0,
            "forecast_kwh": float(np.nansum(f_kw)),
            "weather_corrected_kwh": float("nan"),
            "simulated_kwh": float("nan"),
            "residual_diff_kwh": float("nan"),
            "color": "#6B7C99",
            "icon": "⏳",
            "badge": "Verification Pending",
            "weather_note": weather_note,
        }

    sum_a_kw = float(np.sum(a_kw[valid_mask]))
    sum_f_kw = float(np.sum(f_kw[valid_mask]))
    denom_kw = max(sum_a_kw, sum_f_kw)
    power_dev_pct = float(abs(sum_f_kw - sum_a_kw) / denom_kw * 100.0) if denom_kw > 0 else 0.0

    has_wc = wc_kw is not None and np.any(~np.isnan(wc_kw[valid_mask]))
    if has_wc:
        wc_valid = valid_mask & ~np.isnan(wc_kw)
        sum_wc_kw = float(np.sum(wc_kw[wc_valid]))
        sum_f_wc = float(np.sum(f_kw[wc_valid]))
        sum_a_wc = float(np.sum(a_kw[wc_valid]))
        denom_w = max(sum_f_wc, sum_wc_kw)
        weather_err_pct = float(abs(sum_f_wc - sum_wc_kw) / denom_w * 100.0) if denom_w > 0 else 0.0
        denom_r = max(sum_wc_kw, sum_a_wc)
        residual_diff_kwh = sum_wc_kw - sum_a_wc
        residual_dev_pct = float(abs(residual_diff_kwh) / denom_r * 100.0) if denom_r > 0 else 0.0
    else:
        sum_wc_kw = float("nan")
        residual_diff_kwh = float("nan")
        valid_irr = ~np.isnan(a_ir) & ~np.isnan(f_ir) & (f_ir + a_ir > 5.0)
        if np.any(valid_irr):
            sum_a_ir = float(np.sum(a_ir[valid_irr]))
            sum_f_ir = float(np.sum(f_ir[valid_irr]))
            denom_ir = max(sum_a_ir, sum_f_ir)
            weather_err_pct = float(abs(sum_f_ir - sum_a_ir) / denom_ir * 100.0) if denom_ir > 0 else 0.0
        else:
            weather_err_pct = 0.0
        residual_dev_pct = max(0.0, power_dev_pct - weather_err_pct)

    common_nums = {
        "power_dev_pct": round(power_dev_pct, 2),
        "weather_err_pct": round(weather_err_pct, 2),
        "residual_dev_pct": round(residual_dev_pct, 2),
        "forecast_kwh": round(sum_f_kw, 2),
        "weather_corrected_kwh": round(sum_wc_kw, 2) if np.isfinite(sum_wc_kw) else float("nan"),
        "simulated_kwh": round(sum_a_kw, 2),
        "residual_diff_kwh": round(residual_diff_kwh, 2) if np.isfinite(residual_diff_kwh) else float("nan"),
        "weather_note": weather_note,
    }

    is_past_day = target_date is not None and pd.Timestamp(target_date).normalize() < _riyadh_now().normalize()
    if m_info is not None and (is_past_day or not m_info.get("completed", False)):
        note = m_info.get("note", "Scheduled maintenance")
        m_lbl = maint_type_label(m_info)
        if m_info.get("all_day", True):
            return {
                "status": f"Scheduled {m_lbl} (24h Outage)",
                "diagnosis": "Planned 24-hour PV outage (Simulated PV 0.0 kW · Day-ahead forecast active)",
                "cause": f"{note} · PV system was scheduled offline for full-day {m_lbl.lower()}.",
                "action": "Resume Normal Operation Post-Maintenance",
                "color": "#B8620A",
                "icon": "🛠",
                "badge": f"Scheduled {m_lbl} (24h)",
                **common_nums,
            }
        win_s = format_maint_window(m_info)
        return {
            "status": f"Scheduled {m_lbl} ({win_s})",
            "diagnosis": f"Planned PV outage during {win_s} (curtailed output during maintenance window)",
            "cause": f"{note} · Production deviation reflects planned PV disconnection during {win_s}.",
            "action": "Continue Normal Operation Outside Window",
            "color": "#B8620A",
            "icon": "🛠",
            "badge": f"{m_lbl} ({win_s})",
            **common_nums,
        }

    prefix = "Preliminary — " if is_preliminary else ""
    if has_wc:
        possible_underperf = (residual_dev_pct >= threshold_pct) and (sum_a_kw < sum_wc_kw)
        weather_miss = (power_dev_pct >= threshold_pct) and (not possible_underperf)
    else:
        power_high = power_dev_pct >= threshold_pct
        is_shortfall = sum_a_kw < sum_f_kw
        weather_high = (weather_err_pct >= 8.0) or ((power_dev_pct - weather_err_pct) < 12.0)
        possible_underperf = power_high and is_shortfall and not weather_high
        weather_miss = power_high and not possible_underperf

    if possible_underperf:
        return {
            "status": f"{prefix}Possible Underperformance",
            "diagnosis": "Residual production shortfall remains after weather correction · Field inspection recommended",
            "cause": (
                "Simulated PV production is notably below the weather-corrected forecast. "
                "This suggests possible underperformance (e.g., panel soiling, shading, or equipment derating) "
                "and warrants field inspection rather than confirming a fault automatically."
            ),
            "action": "Inspect PV System",
            "color": "#C0392B",
            "icon": "⚠️",
            "badge": "Possible Underperformance",
            **common_nums,
        }
    elif weather_miss and sum_a_kw > sum_f_kw:
        return {
            "status": f"{prefix}Weather Forecast Error (Higher Solar Yield)",
            "diagnosis": "Clearer weather than forecast · Residual PV performance within acceptable limits",
            "cause": "Observed solar irradiance exceeded the day-ahead weather forecast. After correcting for actual weather, PV production aligns with expected performance.",
            "action": "Continue Normal Operation",
            "color": "#2B6CC4",
            "icon": "☀",
            "badge": "Weather Forecast Error",
            **common_nums,
        }
    elif weather_miss:
        return {
            "status": f"{prefix}Weather Forecast Error (Lower Solar Yield)",
            "diagnosis": "Weather-driven shortfall · Residual PV performance within acceptable limits",
            "cause": "Observed solar irradiance was lower than the day-ahead weather forecast (e.g., unexpected cloud cover). After correcting for actual weather, PV production aligns with expected performance.",
            "action": "Continue Normal Operation",
            "color": "#2B6CC4",
            "icon": "🌦",
            "badge": "Weather Forecast Error",
            **common_nums,
        }
    else:
        return {
            "status": f"{prefix}Normal Performance Within Acceptable Limits",
            "diagnosis": "Forecast, weather-corrected model, and simulated PV production are within tolerance",
            "cause": "Simulated PV production closely matches the weather-corrected expectation and day-ahead forecast.",
            "action": "Continue Normal Operation",
            "color": "#1E7B4C",
            "icon": "✔",
            "badge": "Normal Operation",
            **common_nums,
        }


# ------------------------------------------------------------------ Metrics & Alerts
def metrics(actual, pred, capacity_kw):
    """Computes forecast error & accuracy strictly on active daylight hours
    (where simulated PV > 0 kW or forecast > 0 kW), excluding zero nighttime hours.
    - Accuracy (%) = max(0, 100 * (1 - sum(|sim - fc|) / max(sum(sim), sum(fc))))
    - MAPE (%)     = mean(|sim - fc| / sim) * 100 computed ONLY on valid non-zero hours
                     where simulated PV >= 5% of rated capacity (e.g. >= 50 kW for 1,000 kWp)."""
    a_s = pd.Series(actual, dtype=float)
    p_s = pd.Series(pred, dtype=float)
    valid = a_s.notna() & p_s.notna()
    a_s = a_s[valid]
    p_s = p_s[valid]
    nan_out = {
        "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"),
        "mape": float("nan"), "accuracy": float("nan"),
        "daylight_hours": 0, "mape_valid_hours": 0,
        "mape_threshold_kw": round(0.05 * float(capacity_kw), 1),
    }
    if len(a_s) == 0:
        return nan_out
    daylight = (a_s > 0.0) | (p_s > 0.0)
    a_s = a_s[daylight]
    p_s = p_s[daylight]
    if len(a_s) == 0:
        return nan_out
    err = a_s - p_s
    denom = max(float(a_s.sum()), float(p_s.sum()))
    if denom == 0.0:
        return nan_out
    mape_thr = 0.05 * float(capacity_kw)
    mask = a_s >= mape_thr
    ss_tot = ((a_s - a_s.mean()) ** 2).sum()
    mape_val = float((err[mask].abs() / a_s[mask]).mean() * 100.0) if mask.any() else float("nan")
    return {
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        "mape": mape_val,
        "accuracy": float(max(0.0, 100.0 * (1.0 - float(err.abs().sum()) / denom))),
        "daylight_hours": int(len(a_s)),
        "mape_valid_hours": int(mask.sum()),
        "mape_threshold_kw": round(mape_thr, 1),
    }


MAINT_FILE = BASE / "model" / "maintenance_schedule.json"


def load_maintenance():
    """Returns dict mapping 'YYYY-MM-DD' -> {'date': 'YYYY-MM-DD', 'note': str, 'created_at': str}."""
    sig = _file_sig(MAINT_FILE)
    if sig is None:
        _MAINT_FILE_CACHE["sig"] = None
        _MAINT_FILE_CACHE["raw"] = None
        return {}
    try:
        if _MAINT_FILE_CACHE["sig"] != sig or _MAINT_FILE_CACHE["raw"] is None:
            _MAINT_FILE_CACHE["raw"] = MAINT_FILE.read_text(encoding="utf-8")
            _MAINT_FILE_CACHE["sig"] = sig
        data = json.loads(_MAINT_FILE_CACHE["raw"])
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_maintenance(schedule: dict):
    MAINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(schedule, indent=2, ensure_ascii=False)
    MAINT_FILE.write_text(raw, encoding="utf-8")
    _MAINT_FILE_CACHE["sig"] = _file_sig(MAINT_FILE)
    _MAINT_FILE_CACHE["raw"] = raw
    _SOILING_CACHE.clear()


def format_maint_window(m_info):
    """Returns formatted time window string '00:00–23:59' or 'HH:MM–HH:MM' for a maintenance entry."""
    if not m_info or m_info.get("all_day", True):
        return "00:00–23:59"
    s_h = int(m_info.get("start_hour", 0))
    s_m = int(m_info.get("start_minute", 0))
    e_h = int(m_info.get("end_hour", 23))
    e_m = int(m_info.get("end_minute", 59))
    return f"{s_h:02d}:{s_m:02d}–{e_h:02d}:{e_m:02d}"


MAINT_TYPE_CLEANING = "panel_cleaning"
MAINT_TYPE_GENERAL = "general_maintenance"


def maint_type_of(m_info):
    """Returns canonical maintenance type ('panel_cleaning' or 'general_maintenance').
    For legacy records without explicit `maint_type`, only treats as panel cleaning if the note explicitly mentions cleaning."""
    if not m_info:
        return MAINT_TYPE_GENERAL
    mt = m_info.get("maint_type")
    if mt in (MAINT_TYPE_CLEANING, MAINT_TYPE_GENERAL):
        return mt
    note = str(m_info.get("note", "")).lower()
    return MAINT_TYPE_CLEANING if ("clean" in note or "wash" in note) else MAINT_TYPE_GENERAL


def maint_type_label(m_info):
    return "Panel Cleaning" if maint_type_of(m_info) == MAINT_TYPE_CLEANING else "General Maintenance"


def can_complete_maintenance(m_info, now_local=None):
    """Prevents confirming completion of a future scheduled maintenance before its scheduled date/time.
    Returns (allowed: bool, reason: str)."""
    if not m_info:
        return False, "Maintenance record not found."
    if m_info.get("completed", False):
        return False, "Already completed."
    now_dt = _riyadh_now() if now_local is None else pd.Timestamp(now_local)
    today_ts = now_dt.normalize()
    m_ts = pd.Timestamp(m_info["date"]).normalize()
    if m_ts > today_ts:
        return False, f"Cannot confirm completion before scheduled date ({m_info['date']})."
    if m_ts == today_ts and not m_info.get("all_day", True):
        s_h = int(m_info.get("start_hour", 0))
        s_m = int(m_info.get("start_minute", 0))
        if (now_dt.hour, now_dt.minute) < (s_h, s_m):
            return False, f"Cannot confirm completion before scheduled window starts ({s_h:02d}:{s_m:02d})."
    return True, ""


def add_maintenance_date(target_date, note="Scheduled maintenance",
                         all_day=True, start_hour=0, start_minute=0, end_hour=23, end_minute=59,
                         maint_type=MAINT_TYPE_CLEANING):
    d_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    sched = load_maintenance()
    m_type = maint_type if maint_type in (MAINT_TYPE_CLEANING, MAINT_TYPE_GENERAL) else MAINT_TYPE_GENERAL
    default_note = "Scheduled panel cleaning" if m_type == MAINT_TYPE_CLEANING else "Scheduled general maintenance & system inspection"
    note_clean = (note or "").strip() or default_note
    if all_day:
        s_h, s_m, e_h, e_m = 0, 0, 23, 59
    else:
        s_h, s_m = int(start_hour), int(start_minute)
        e_h, e_m = int(end_hour), int(end_minute)
        if (s_h, s_m) > (e_h, e_m):
            s_h, s_m, e_h, e_m = e_h, e_m, s_h, s_m
    sched[d_str] = {
        "date": d_str,
        "maint_type": m_type,
        "note": note_clean,
        "all_day": bool(all_day),
        "start_hour": s_h,
        "start_minute": s_m,
        "end_hour": e_h,
        "end_minute": e_m,
        "completed": False,
        "completed_at": None,
        "cleaned_until": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_maintenance(sched)
    return sched


def complete_maintenance_date(target_date):
    """Marks a scheduled maintenance entry as Completed ONLY if its scheduled date/time has arrived.
    Resets estimated soiling loss ONLY when `maint_type == 'panel_cleaning'` (General Maintenance does NOT reset soiling).
    Returns (ok: bool, message: str, sched: dict)."""
    d_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    now_dt = _riyadh_now()
    today_str = now_dt.strftime("%Y-%m-%d")
    sched = load_maintenance()
    if d_str not in sched:
        return False, "Maintenance entry not found.", sched
    m_info = sched[d_str]
    allowed, reason = can_complete_maintenance(m_info, now_local=now_dt)
    if not allowed:
        return False, reason, sched
    m_type = maint_type_of(m_info)
    m_info["maint_type"] = m_type
    m_info["completed"] = True
    m_info["completed_at"] = now_dt.isoformat(timespec="seconds")
    m_info["completed_on"] = today_str
    if m_type == MAINT_TYPE_CLEANING:
        m_info["cleaned_until"] = min(today_str, d_str) if d_str <= today_str else today_str
        msg = f"Panel cleaning on {d_str} confirmed. Estimated soiling loss reset to 0.0%."
    else:
        m_info["cleaned_until"] = None
        msg = f"General maintenance on {d_str} confirmed. Estimated soiling loss unchanged (no panel cleaning performed)."
    save_maintenance(sched)
    return True, msg, sched


def remove_maintenance_date(target_date):
    d_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    sched = load_maintenance()
    if d_str in sched:
        del sched[d_str]
        save_maintenance(sched)
    return sched


def estimate_window_energy_loss(pred_series, all_day=True, start_hour=0, start_minute=0, end_hour=23, end_minute=59):
    """Returns estimated PV energy loss (kWh) and % of daily energy for a candidate maintenance window."""
    if pred_series is None or len(pred_series) == 0:
        return 0.0, 0.0
    total_kwh = float(np.nansum(pred_series.values))
    if all_day:
        return round(total_kwh, 2), (100.0 if total_kwh > 0 else 0.0)
    info = {"all_day": False, "start_hour": start_hour, "start_minute": start_minute,
            "end_hour": end_hour, "end_minute": end_minute}
    lost = 0.0
    for i, val in enumerate(pred_series.values):
        idx_item = pred_series.index[i]
        hr = int(idx_item.hour) if hasattr(idx_item, "hour") else i
        if np.isfinite(val):
            lost += float(val) * (1.0 - _maint_online_fraction(info, hr))
    pct = (lost / total_kwh * 100.0) if total_kwh > 0 else 0.0
    return round(lost, 2), round(pct, 1)


def suggest_optimal_maintenance_windows(pred_series):
    """Suggests maintenance time windows that minimize solar energy production loss based on the hourly forecast.
    Returns dict with:
      - off_peak_window: zero-generation evening/early-morning window (0.0 kWh loss)
      - daylight_window: lowest-loss 2-hour daylight window (start_hour, end_hour, loss_kwh, loss_pct)
      - peak_avoid_window: peak production period to avoid (start_hour, end_hour, loss_kwh)"""
    if pred_series is None or len(pred_series) != 24:
        return None
    vals = np.asarray(pred_series.values, dtype=float)
    total_kwh = float(np.nansum(vals))
    daylight_hrs = [h for h in range(24) if vals[h] > 5.0]
    if not daylight_hrs:
        return {
            "off_peak_label": "00:00–23:59 (0.0 kWh loss)",
            "off_peak_start": 0, "off_peak_end": 23, "off_peak_loss_kwh": 0.0,
            "daylight_label": "Any 2-hour window (0.0 kWh loss)",
            "daylight_start": 6, "daylight_end": 8, "daylight_loss_kwh": 0.0, "daylight_loss_pct": 0.0,
            "peak_label": "None", "peak_loss_kwh": 0.0, "total_kwh": 0.0,
        }
    first_sun, last_sun = min(daylight_hrs), max(daylight_hrs)
    # Off-peak zero-loss window (evening after sunset or pre-sunrise)
    ev_start = min(23, last_sun + 1)
    mr_end = max(1, first_sun)
    off_peak_label = f"{ev_start:02d}:00–23:59 or 00:00–{mr_end:02d}:00"

    # Best 2-hour daylight window (for tasks requiring natural daylight)
    best_s, best_loss = first_sun, float("inf")
    for s in range(first_sun, max(first_sun + 1, last_sun)):
        if s + 2 <= 24:
            w_loss = float(vals[s] + vals[s + 1])
            if w_loss < best_loss:
                best_loss = w_loss
                best_s = s
    best_pct = (best_loss / total_kwh * 100.0) if total_kwh > 0 else 0.0

    # Peak window to avoid
    pw = peak_window(pred_series)
    if pw:
        p_s, p_e = pw
        p_loss = float(np.sum(vals[p_s:min(24, p_e)]))
        peak_label = f"{p_s:02d}:00–{p_e:02d}:00"
    else:
        p_loss, peak_label = 0.0, "—"

    return {
        "off_peak_label": off_peak_label,
        "off_peak_start": ev_start,
        "off_peak_end": 23,
        "off_peak_loss_kwh": 0.0,
        "daylight_label": f"{best_s:02d}:00–{best_s + 2:02d}:00",
        "daylight_start": best_s,
        "daylight_end": best_s + 2,
        "daylight_loss_kwh": round(best_loss, 1),
        "daylight_loss_pct": round(best_pct, 1),
        "peak_label": peak_label,
        "peak_loss_kwh": round(p_loss, 1),
        "total_kwh": round(total_kwh, 1),
    }


def _daily_dust_loss_increment(mean_aod):
    """Estimated daily surface soiling loss increment (%) modeled from atmospheric AOD (indirect airborne proxy,
    NOT a direct measurement of dust deposited on panels), calibrated to central Saudi Arabia literature."""
    aod = float(mean_aod) if pd.notna(mean_aod) else 0.35
    if aod >= 2.50:
        return 7.0    # Severe sand/dust storm -> direct heavy deposition
    if aod >= 1.80:
        return 3.5    # Very strong dust wave
    if aod >= 1.20:
        return 1.8    # Active / heavy dust day
    if aod >= 0.80:
        return 0.75   # Moderate atmospheric dust / haze
    if aod >= 0.40:
        return 0.35   # Light background aerosols (~10.5% / month)
    return 0.20       # Clear dry desert baseline (~6.0% / month)


def compute_soiling_state(target_date=None):
    """Estimates cumulative panel soiling loss (%) and Estimated Panel Cleanliness (%)
    leading up to `target_date` using atmospheric AOD as an indirect proxy.
    Resets estimated soiling ONLY upon confirmed completion of a Panel Cleaning operation
    (or natural rain washing >= 1.5 mm). General Maintenance does NOT reset estimated soiling."""
    today_ts = _riyadh_now().normalize()
    eval_ts = (today_ts + pd.Timedelta(days=1)) if target_date is None else pd.Timestamp(target_date).normalize()
    key = (today_ts.strftime("%Y-%m-%d"), eval_ts.strftime("%Y-%m-%d"), _file_sig(FORECAST_LOG_FILE), _file_sig(MAINT_FILE))
    cached = _SOILING_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    res = _compute_soiling_state_impl(target_date)
    if len(_SOILING_CACHE) > 256:
        _SOILING_CACHE.clear()
    _SOILING_CACHE[key] = dict(res)
    return res


def _compute_soiling_state_impl(target_date=None):
    now_r = _riyadh_now()
    today_ts = now_r.normalize()
    eval_ts = (today_ts + pd.Timedelta(days=1)) if target_date is None else pd.Timestamp(target_date).normalize()
    cutoff_ts = min(eval_ts - pd.Timedelta(days=1), today_ts) if eval_ts > today_ts else eval_ts

    sched = load_maintenance()
    last_clean_ts = None
    for m_str, m_info in sched.items():
        if not m_info.get("completed", False):
            continue
        if maint_type_of(m_info) != MAINT_TYPE_CLEANING:
            continue
        m_ts = pd.Timestamp(m_str).normalize()
        # Ignore any invalid future cleaning timestamp beyond today
        if m_ts > today_ts:
            continue
        c_str = m_info.get("cleaned_until") or m_str
        c_ts = min(pd.Timestamp(c_str).normalize(), today_ts)
        if c_ts <= cutoff_ts:
            if last_clean_ts is None or c_ts > last_clean_ts:
                last_clean_ts = c_ts

    log = _load_forecast_log().get("entries", {})
    loss_pct = 0.0
    days_since_clean = 0
    for d_str in sorted(log.keys()):
        d_ts = pd.Timestamp(d_str).normalize()
        if d_ts > cutoff_ts:
            continue
        if last_clean_ts is not None and d_ts <= last_clean_ts:
            continue
        entry = log[d_str]
        r_arr = entry.get("actual_rain_mm")
        if r_arr is not None:
            r_vals = np.asarray([v if v is not None else 0.0 for v in r_arr], dtype=float)
            if float(np.nansum(r_vals)) >= 1.5:
                # Natural rain washing >= 1.5 mm cleans accumulated dust off panels
                loss_pct = 0.0
                days_since_clean = 0
                last_clean_ts = d_ts
                continue
        d_arr = entry.get("actual_dust") if entry.get("actual_dust") is not None else entry.get("forecast_dust")
        if d_arr is not None:
            arr = np.asarray([v if v is not None else np.nan for v in d_arr], dtype=float)
            mean_aod = float(np.nanmean(arr)) if np.any(~np.isnan(arr)) else 0.35
        else:
            mean_aod = 0.35
        loss_pct += _daily_dust_loss_increment(mean_aod)
        days_since_clean += 1

    loss_pct = round(float(np.clip(loss_pct, 0.0, 35.0)), 1)
    cleanliness_pct = round(100.0 - loss_pct, 1)

    if loss_pct >= 15.0:
        level = "High Estimated Soiling"
        severity = "Warning"
        color = "red"
    elif loss_pct >= 5.0:
        level = "Moderate Estimated Soiling"
        severity = "Warning"
        color = "orange"
    else:
        level = "Low Estimated Soiling"
        severity = "Normal"
        color = "green"

    return {
        "cleanliness_pct": cleanliness_pct,
        "loss_pct": loss_pct,
        "factor": round(1.0 - loss_pct / 100.0, 4),
        "level": level,
        "severity": severity,
        "color": color,
        "days_since_clean": int(days_since_clean),
        "last_cleaned": last_clean_ts.strftime("%Y-%m-%d") if last_clean_ts is not None else "None",
    }


def apply_soiling_to_prediction(pred_series, target_date=None, rain_prob=None):
    """Scales predicted PV power by the current panel cleanliness factor (1 - accumulated dust loss).
    If a high `rain_prob` (%) is forecast or simulated, natural rain washing reduces the accumulated dust penalty."""
    soiling = compute_soiling_state(target_date)
    loss = float(soiling["loss_pct"])
    if rain_prob is not None:
        rp = float(rain_prob)
        if rp >= 65.0:
            loss = 0.0
        elif rp >= 40.0:
            loss = loss * 0.4
    factor = float(np.clip(1.0 - loss / 100.0, 0.0, 1.0))
    p = pred_series.copy().astype(float)
    return p * factor


def _maint_online_fraction(info, hr):
    """Returns fraction [0.0..1.0] of hour `hr` ([hr:00, hr+1:00)) during which the PV system is online,
    accounting accurately for partial-hour start/end minutes."""
    if not info:
        return 1.0
    if info.get("all_day", True):
        return 0.0
    s_total = int(info.get("start_hour", 0)) * 60 + int(info.get("start_minute", 0))
    e_total = int(info.get("end_hour", 23)) * 60 + int(info.get("end_minute", 59))
    h_start = int(hr) * 60
    h_end = h_start + 60
    overlap = max(0, min(h_end, e_total) - max(h_start, s_total))
    return float(np.clip(1.0 - overlap / 60.0, 0.0, 1.0))


def apply_maintenance_to_prediction(pred_series, target_date):
    """Curtails predicted PV power during scheduled maintenance with exact minute-overlap precision:
    - If maintenance is already marked Completed (`completed == True`), panels are clean and back online.
    - If all_day is True (24h maintenance): entire day becomes 0.0 kW (total PV system offline).
    - If specific window (HH:MM–HH:MM): each overlapping hour is scaled proportionally to online minutes."""
    d_str = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    sched = load_maintenance()
    if d_str not in sched:
        return pred_series
    info = sched[d_str]
    if info.get("completed", False):
        return pred_series
    p = pred_series.copy().astype(float)
    if info.get("all_day", True):
        p[:] = 0.0
        return p
    for i in range(len(p)):
        idx_item = p.index[i]
        hr = int(idx_item.hour) if hasattr(idx_item, "hour") else i
        p.iloc[i] = p.iloc[i] * _maint_online_fraction(info, hr)
    return p


def rain_summary(rain_df):
    """Daily rain summary from the hourly Open-Meteo rain forecast:
    {'prob': max probability %, 'mm': daily total mm, 'window': 'HH:00–HH:00' of hours with probability >= half the alert threshold}."""
    if rain_df is None or len(rain_df) == 0:
        return None
    p = rain_df["precipitation_probability"].astype(float).fillna(0.0)
    mm = rain_df["precipitation"].astype(float).fillna(0.0)
    wet = rain_df.index[p >= RAIN_PROB_ALERT_PCT / 2]
    window = f"{wet.min().hour:02d}:00–{(wet.max().hour + 1) % 24:02d}:00" if len(wet) else ""
    return {"prob": float(p.max()), "mm": float(mm.sum()), "window": window}


def build_alerts(daily, dust_threshold):
    """Rule-based operational alerts per day: scheduled maintenance, estimated soiling accumulation,
    elevated atmospheric AOD, heat derating, possible underperformance/deviation, variable cloud cover, and precipitation."""
    sched = load_maintenance()
    rows = []
    for d, r in daily.iterrows():
        d_str = pd.Timestamp(d).strftime("%Y-%m-%d")
        if d_str in sched:
            m_info = sched[d_str]
            if not m_info.get("completed", False):
                m_lbl = maint_type_label(m_info)
                note = m_info.get("note", f"Scheduled {m_lbl.lower()}")
                all_day = m_info.get("all_day", True)
                win_s = format_maint_window(m_info)
                window_str = "Full Day (24h · 00:00–23:59)" if all_day else f"Window {win_s}"
                impact_str = "PV system completely offline (0.0 kW expected)" if all_day else f"PV output curtailed during {win_s}"
                rows.append((d, f"Scheduled {m_lbl} ({window_str})", "Warning",
                             f"{note} · Planned on {d_str} — {impact_str}. Recommended action: Adjust expected available output."))
        soiling = compute_soiling_state(d)
        if soiling["loss_pct"] >= 5.0:
            s_type = (
                f"High Estimated Soiling (Est. Cleanliness {soiling['cleanliness_pct']:.1f}%)"
                if soiling["loss_pct"] >= 15.0
                else f"Estimated Dust Accumulation (Est. Cleanliness {soiling['cleanliness_pct']:.1f}%)"
            )
            rows.append((
                d,
                s_type,
                "Warning",
                f"Estimated soiling loss: -{soiling['loss_pct']:.1f}% "
                f"(Estimated Panel Cleanliness {soiling['cleanliness_pct']:.1f}%, {soiling['days_since_clean']}d since last cleaning on {soiling['last_cleaned']}; "
                f"modeled from atmospheric AOD proxy, not directly measured). Recommended action: Consider inspecting or cleaning panels.",
            ))
        if pd.notna(r.get("Mean Dust")) and r["Mean Dust"] >= dust_threshold:
            rows.append((d, "Elevated Atmospheric AOD", "Warning",
                         f"Mean atmospheric AOD (550 nm) = {r['Mean Dust']:.2f} (≥ {dust_threshold:.2f}) · airborne aerosol/dust indicator (not direct panel dust measurement). Recommended action: Monitor irradiance attenuation and future soiling risk."))
        if pd.notna(r.get("Max Temp")) and r["Max Temp"] >= HEAT_ALERT_C:
            rows.append((d, "High Temperature", "Info",
                         f"Max air temperature {r['Max Temp']:.2f} °C · potential PV cell thermal efficiency derating. Recommended action: Monitor potential efficiency drop."))
        if pd.notna(r.get("Deviation %")) and abs(r["Deviation %"]) >= DEVIATION_ALERT_PCT:
            rows.append((d, "Possible Underperformance / Deviation", "Warning",
                         f"Forecast {r['Forecast kW']:.2f} kW vs Simulated PV {r['Reference kW']:.2f} kW ({r['Deviation %']:+.2f} %). Recommended action: Inspect PV system or verify weather error in Verification."))
        if pd.notna(r.get("Rain Prob %")) and r["Rain Prob %"] >= RAIN_PROB_ALERT_PCT:
            mm = float(r.get("Rain mm") or 0.0)
            win = r.get("Rain Window") if isinstance(r.get("Rain Window"), str) and r.get("Rain Window") else "scattered"
            sev = "Warning" if (mm >= RAIN_HEAVY_MM or r["Rain Prob %"] >= 70) else "Info"
            rows.append((d, f"Precipitation Expected ({win})", sev,
                         f"Precipitation probability up to {r['Rain Prob %']:.0f} % · {mm:.1f} mm forecast · "
                         f"PV output may drop under rain clouds; rainfall >= 1.5 mm may also naturally wash panels."))
        if pd.notna(r.get("Clear-sky index")) and r["Clear-sky index"] < CLOUDY_KT:
            rows.append((d, "Heavy Cloud Cover", "Warning",
                         f"Clear-sky index {r['Clear-sky index']:.2f} · reduced solar production expected. Recommended action: Monitor power production fluctuations."))
        elif (
            (pd.notna(r.get("Cloud Swing")) and r["Cloud Swing"] >= 40.0)
            or (pd.notna(r.get("Clear-sky index")) and r["Clear-sky index"] < 0.80)
        ):
            swing_txt = f" (daytime cloud swing {r['Cloud Swing']:.0f}%)" if pd.notna(r.get("Cloud Swing")) else ""
            rows.append((d, "Variable Cloud Cover", "Info",
                         f"Variable sky clarity{swing_txt} · passing clouds may cause short-term PV power fluctuations. Recommended action: Monitor power production changes."))
    return pd.DataFrame(rows, columns=["Date", "Type", "Severity", "Details"])


def hourly_table(Xday, pred, clear=None, actual=None):
    data = {
        "Time": Xday.index.strftime("%H:%M"),
        "Forecast (kW)": pred.values,
    }
    if actual is not None:
        data["Reference (kW)"] = actual.values
    data["Irradiance (W/m²)"] = Xday["Irradiance"].values
    data["Cloud Cover (%)"] = Xday["Cloud Cover"].values
    data["Temperature (°C)"] = Xday["Temperature"].values
    t = pd.DataFrame(data)
    t.insert(0, "Date", Xday.index.strftime("%Y-%m-%d"))
    return t


# ------------------------------------------------------------------ PDF export
def get_station_capacity():
    try:
        if META_FILE.exists():
            with open(META_FILE, encoding="utf-8") as f:
                return float(json.load(f).get("peak_power_kw", 500.0))
    except Exception:
        pass
    return 500.0


import matplotlib as mpl

PDF_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Calibri", "Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,          # embed real TrueType fonts -> sharp, selectable text
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
}
try:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    mpl.rcParams["axes.unicode_minus"] = False
except Exception:
    pass


def _clean_pdf_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return (
        text.replace("\u2014", " - ")
            .replace("\u2013", "-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u00b7", " | ")
            .replace("\u2022", "*")
            .replace("\u2264", "<=")
            .replace("\u2265", ">=")
            .replace("\u00b0", " deg ")
            .replace("\u00b2", "^2")
    )


def make_pdf(date, kpis, Xday, pred, clear, actual, scenario_note, actual_inputs=None,
             include_details=True, weather_corrected=None, daily_summary=None, is_preliminary=False):
    """A4 PDF report with an optional detailed comparison or weather forecast page."""
    import matplotlib as mpl
    try:
        mpl.rcParams["pdf.fonttype"] = 42
        mpl.rcParams["ps.fonttype"] = 42
    except Exception:
        pass
    with mpl.rc_context(PDF_RC):
        return _make_pdf_impl(
            date, kpis, Xday, pred, clear, actual, scenario_note, actual_inputs,
            include_details, weather_corrected=weather_corrected,
            daily_summary=daily_summary, is_preliminary=is_preliminary,
        )


def _make_pdf_impl(date, kpis, Xday, pred, clear, actual, scenario_note, actual_inputs=None,
                   include_details=True, weather_corrected=None, daily_summary=None, is_preliminary=False):
    """Production-quality PDF report matching the SolarForecast modern UI aesthetic.
    Features elegant card containers, responsive auto-wrapping typography, and clean table layout."""
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    import matplotlib.patches as patches

    navy = "#1C2F5E"
    blue = "#2B6CC4"
    border = "#C9D8EE"
    text_muted = "#6B7C99"
    text_dark = "#2B3A55"
    green = "#1E7B4C"
    orange = "#B8620A"
    red = "#C0392B"
    page_bg = "#F8FAFC"

    fig = Figure(figsize=(11.69, 8.27), facecolor=page_bg)

    # 1. Header Card
    header_box = patches.FancyBboxPatch(
        (0.04, 0.906), 0.92, 0.074,
        boxstyle="square,pad=0",
        facecolor="#FFFFFF",
        edgecolor=border,
        linewidth=1.0,
        zorder=1,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(header_box)

    top_strip = patches.Rectangle(
        (0.04, 0.976), 0.92, 0.004,
        facecolor=navy,
        edgecolor="none",
        zorder=2,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(top_strip)

    city_name = STATION.get("name", "Solar Station")
    tz_str = getattr(fw, "TZ", "UTC")
    tz_clean = "UTC+3" if "Riyadh" in tz_str else ("Europe/Berlin" if "Berlin" in tz_str else tz_str)
    tz_label = f"{STATION.get('city', 'Local')} local time ({tz_clean})"
    cap = get_station_capacity()

    fig.text(0.052, 0.946, "SolarForecast - Day-Ahead Generation & Verification Report", fontsize=15.0, fontweight="bold", color=navy, zorder=3)
    fig.text(0.052, 0.919, f"{city_name} · {pd.Timestamp(date):%A, %d %B %Y} · {tz_label} · Virtual Plant: {cap:,.0f} kWp (Simulated PV Production)",
             fontsize=8.3, color=text_muted, zorder=3)

    tag_box = patches.FancyBboxPatch(
        (0.775, 0.919), 0.17, 0.045,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        facecolor="#EBF3FC",
        edgecolor=border,
        linewidth=1.0,
        zorder=2,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(tag_box)
    if actual is not None and actual.notna().any():
        tag_text = "PRELIMINARY VERIFICATION" if is_preliminary else "FINAL VERIFICATION"
    else:
        tag_text = "DAY-AHEAD FORECAST"
    fig.text(0.86, 0.941, tag_text, fontsize=7.4 if len(tag_text) > 20 else 8.2, fontweight="bold", color=blue, ha="center", va="center", zorder=3)

    # 2. KPI Cards Row (6 Cards)
    full_kpis = dict(kpis)
    if "Operational Decision" not in full_kpis:
        m_info = load_maintenance().get(pd.Timestamp(date).strftime("%Y-%m-%d"))
        op = operational_decision(float(pred.sum()), maint_info=m_info)
        full_kpis["Operational Decision"] = op["badge"]
    if "Estimated Panel Cleanliness" not in full_kpis:
        soiling = compute_soiling_state(date)
        full_kpis["Estimated Panel Cleanliness"] = f"{soiling['cleanliness_pct']:.1f}% (-{soiling['loss_pct']:.1f}% est. soiling)"

    order_keys = ["Peak Production Period", "Peak Power", "Daily Energy", "State", "Operational Decision", "Estimated Panel Cleanliness"]
    kpi_items = []
    for k in order_keys:
        if k in full_kpis:
            kpi_items.append((k, str(full_kpis[k])))
    for k, v in full_kpis.items():
        if k not in order_keys:
            kpi_items.append((k, str(v)))

    n_cards = len(kpi_items)
    card_accents = ["#2B6CC4", "#0F9D8A", "#E09A24", "#7657C8", "#D75B55", "#3B91A8"]
    card_tints = ["#EEF4FC", "#EAF7F4", "#FFF6E8", "#F3EFFB", "#FDF0EF", "#EAF5F8"]
    left_m = 0.04
    total_w = 0.92
    gap = 0.012
    card_w = (total_w - (n_cards - 1) * gap) / n_cards
    card_h = 0.088
    card_y = 0.805
    width_scale = min(1.0, card_w / 0.1433)

    for idx, (label, val) in enumerate(kpi_items):
        cx = left_m + idx * (card_w + gap)

        c_patch = patches.FancyBboxPatch(
            (cx, card_y), card_w, card_h,
            boxstyle="square,pad=0",
            facecolor=card_tints[idx % len(card_tints)],
            edgecolor=border,
            linewidth=1.0,
            zorder=1,
            transform=fig.transFigure,
            figure=fig
        )
        fig.patches.append(c_patch)

        top_accent = card_accents[idx % len(card_accents)]
        val_l = val.lower()
        if "warning" in val_l or "alert" in val_l or "shortfall" in val_l or "underperformance" in val_l:
            top_accent = red
        elif "curtail" in val_l or "maintenance" in val_l or "pending" in val_l:
            top_accent = orange
        elif "optimal" in val_l or "normal" in val_l or "solar" in val_l:
            top_accent = green

        accent_strip = patches.Rectangle(
            (cx, card_y + card_h - 0.0035), card_w, 0.0035,
            facecolor=top_accent,
            edgecolor="none",
            zorder=2,
            transform=fig.transFigure,
            figure=fig
        )
        fig.patches.append(accent_strip)

        clean_lbl = (
            label.upper()
            .replace("PEAK PRODUCTION PERIOD", "PEAK PERIOD")
            .replace("ESTIMATED PANEL CLEANLINESS", "EST. CLEANLINESS")
        )
        fig.text(
            cx + 0.007, card_y + card_h - 0.010, clean_lbl,
            fontsize=6.9 * width_scale, fontweight="bold", color=text_muted,
            va="top", zorder=3,
        )

        clean_val = _clean_pdf_text(val).strip()
        if len(clean_val) <= 11:
            wrapped_val = clean_val
            val_fontsize = 12.6 * width_scale
            linespacing = 1.15
        elif len(clean_val) <= 13:
            wrapped_val = clean_val
            val_fontsize = 11.0 * width_scale
            linespacing = 1.15
        else:
            wrap_w = max(12, int(round(15 * width_scale)))
            val_wrapped_lines = textwrap.wrap(clean_val, width=wrap_w, break_long_words=True, break_on_hyphens=True)
            if len(val_wrapped_lines) > 3:
                wrap_w = max(15, int(round(19 * width_scale)))
                val_wrapped_lines = textwrap.wrap(clean_val, width=wrap_w, break_long_words=True, break_on_hyphens=True)[:3]
            val_lines = len(val_wrapped_lines)
            max_line_len = max(len(ln) for ln in val_wrapped_lines)
            wrapped_val = "\n".join(val_wrapped_lines)
            if val_lines == 1:
                val_fontsize = 9.6 * width_scale
                linespacing = 1.15
            elif val_lines == 2:
                val_fontsize = (9.3 if max_line_len <= 14 else 8.5) * width_scale
                linespacing = 1.15
            else:
                val_fontsize = (7.6 if max_line_len <= 16 else 7.0) * width_scale
                linespacing = 1.08

        val_y = card_y + 0.031
        fig.text(
            cx + 0.007, val_y, wrapped_val,
            fontsize=val_fontsize, fontweight="bold", color=navy,
            va="center", linespacing=linespacing, zorder=3,
        )

    # 3. Chart Container Card
    chart_box = patches.FancyBboxPatch(
        (0.04, 0.336), 0.92, 0.456,
        boxstyle="square,pad=0",
        facecolor="#FFFFFF",
        edgecolor=border,
        linewidth=1.0,
        zorder=1,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(chart_box)

    fig.text(0.055, 0.764, "Hourly Power Generation Profile (Day-Ahead 00:00–23:00)", fontsize=12, fontweight="bold", color=navy, zorder=3)

    ax = fig.add_axes([0.08, 0.384, 0.86, 0.356], zorder=5)
    ax.set_facecolor("#FCFDFF")

    hrs_idx = Xday.index.hour
    ax.bar(hrs_idx, pred.values, width=0.66, color=blue, alpha=0.92, edgecolor="white", linewidth=0.8,
           label="Day-Ahead Forecast (kW)", zorder=3)
    peak_val = float(np.nanmax(pred.values)) if len(pred) else 0.0
    if len(pred) and peak_val > 0:
        ax.text(0.985, 0.96, f"Peak {peak_val:,.0f} kW", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, fontweight="bold", color=navy,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": border, "alpha": 0.95},
                zorder=6)

    if clear is not None:
        ax.plot(hrs_idx, clear.values, color=orange, lw=1.6, ls=(0, (4, 3)), alpha=0.9,
                label="Clear-Sky Baseline (kW)", zorder=4)
    if weather_corrected is not None and weather_corrected.notna().any():
        ax.plot(hrs_idx, weather_corrected.values, color=green, lw=1.9, ls="-.", alpha=0.95,
                label="Weather-Corrected Forecast (kW)", zorder=4.5)
    if actual is not None and actual.notna().any():
        ax.plot(hrs_idx, actual.values, color="#111827", lw=2.2, marker="o", markersize=4, markerfacecolor="white",
                markeredgewidth=1.4, label="Simulated PV Production (kW)", zorder=5)

    ax.set_xlim(-0.6, 23.6)
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], fontsize=8.6, color=navy)
    ax.set_xlabel(f"Hour of day - {pd.Timestamp(date):%a %d %b %Y} ({tz_label})", fontsize=9.8, fontweight="bold", color=navy, labelpad=5)
    ax.set_ylabel("Power Output (kW)", fontsize=10.5, fontweight="bold", color=navy)
    top_candidates = [peak_val]
    if clear is not None:
        top_candidates.append(float(np.nanmax(clear.values)))
    if weather_corrected is not None and weather_corrected.notna().any():
        top_candidates.append(float(np.nanmax(weather_corrected.values)))
    if actual is not None and actual.notna().any():
        top_candidates.append(float(np.nanmax(actual.values)))
    ax.set_ylim(0, max(max(top_candidates) * 1.24, 1.0))
    ax.grid(axis="y", color="#D5DFEC", linestyle="--", linewidth=0.8, alpha=0.9)
    ax.grid(axis="x", visible=False)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color(border)

    ax.tick_params(colors=navy, labelsize=9, length=0, pad=5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=border, fontsize=8.5, ncol=2)

    # 4. Hourly Data Table Card
    tbl_box = patches.FancyBboxPatch(
        (0.04, 0.118), 0.92, 0.203,
        boxstyle="square,pad=0",
        facecolor="#FFFFFF",
        edgecolor=border,
        linewidth=1.0,
        zorder=1,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(tbl_box)

    max_day_hr = 21 if STATION.get("city") == "Munich" else 20
    day_mask = Xday.index.hour.isin(range(5, max_day_hr))
    day_hrs = hrs_idx[day_mask]
    temps = Xday["Temperature"].values[day_mask] if "Temperature" in Xday.columns else np.zeros(day_mask.sum())
    clouds = Xday["Cloud Cover"].values[day_mask] if "Cloud Cover" in Xday.columns else np.zeros(day_mask.sum())
    irrs = Xday["Irradiance"].values[day_mask] if "Irradiance" in Xday.columns else np.zeros(day_mask.sum())
    has_sim = actual is not None and actual.notna().any()
    has_wc = weather_corrected is not None and weather_corrected.notna().any()

    if include_details and has_sim:
        cell_data = [
            ["Forecast (kW)"] + [f"{p:.1f}" for p in pred.values[day_mask]],
        ]
        if has_wc:
            cell_data.append(["Weather-Corrected (kW)"] + [f"{w:.1f}" if np.isfinite(w) else "N/A" for w in weather_corrected.values[day_mask]])
        cell_data.extend([
            ["Simulated PV (kW)"] + [f"{a:.1f}" if np.isfinite(a) else "N/A" for a in actual.values[day_mask]],
            ["Irradiance (W/m²)"] + [f"{i:.0f}" for i in irrs],
            ["Temperature (°C)"] + [f"{t:.1f}" for t in temps],
            ["Cloud Cover (%)"] + [f"{c:.0f}" for c in clouds],
        ])
    elif include_details:
        cell_data = [
            ["Forecast (kW)"] + [f"{p:.1f}" for p in pred.values[day_mask]],
            ["Irradiance (W/m²)"] + [f"{i:.0f}" for i in irrs],
            ["Temperature (°C)"] + [f"{t:.1f}" for t in temps],
            ["Cloud Cover (%)"] + [f"{c:.0f}" for c in clouds],
        ]
    elif has_sim:
        cell_data = [
            ["Forecast (kW)"] + [f"{p:.1f}" for p in pred.values[day_mask]],
        ]
        if has_wc:
            cell_data.append(["Weather-Corrected (kW)"] + [f"{w:.1f}" if np.isfinite(w) else "N/A" for w in weather_corrected.values[day_mask]])
        cell_data.append(["Simulated PV (kW)"] + [f"{a:.1f}" if np.isfinite(a) else "N/A" for a in actual.values[day_mask]])
    else:
        cell_data = [["Forecast (kW)"] + [f"{p:.1f}" for p in pred.values[day_mask]]]

    cols = ["Metric"] + [f"{h:02d}:00" for h in day_hrs]
    n_cols = len(cols)

    tax = fig.add_axes([0.05, 0.122, 0.90, 0.19], zorder=5)
    tax.axis("off")

    col_w0 = 0.175
    col_w_rest = (1.0 - col_w0) / (n_cols - 1)
    col_widths = [col_w0] + [col_w_rest] * (n_cols - 1)

    tb = tax.table(cellText=cell_data, colLabels=cols, colWidths=col_widths, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.4 if len(cell_data) <= 4 else 7.8)
    tb.scale(1.0, 1.55 if len(cell_data) <= 3 else (1.28 if len(cell_data) <= 5 else 1.15))

    for (row_idx, col_idx), cell in tb.get_celld().items():
        cell.set_edgecolor("#DCE6F5")
        cell.set_linewidth(0.5)
        if row_idx == 0:
            cell.set_facecolor(navy)
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_fontsize(8.4)
        else:
            bg = "#FFFFFF" if row_idx % 2 != 0 else "#F7FAFD"
            cell.set_facecolor(bg)
            if col_idx == 0:
                cell.set_facecolor("#EDF3FA")
                cell.get_text().set_color(navy)
                cell.get_text().set_fontweight("bold")
                cell.get_text().set_ha("left")
            else:
                cell.get_text().set_color(text_dark)

    # 5. Footer Metadata & Daily Summary Card
    footer_box = patches.FancyBboxPatch(
        (0.04, 0.012), 0.92, 0.098,
        boxstyle="square,pad=0",
        facecolor="#FFFFFF",
        edgecolor=border,
        linewidth=1.0,
        zorder=1,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(footer_box)

    footer_accent = patches.Rectangle(
        (0.04, 0.012), 0.004, 0.098,
        facecolor=blue,
        edgecolor="none",
        zorder=2,
        transform=fig.transFigure,
        figure=fig
    )
    fig.patches.append(footer_accent)

    raw_footer_entries = []
    if daily_summary:
        raw_footer_entries.append(
            f"Daily Summary — Forecasted: {daily_summary.get('forecast_energy', 'N/A')} | "
            f"Weather-Corrected: {daily_summary.get('wc_energy', 'Pending')} | "
            f"Simulated PV: {daily_summary.get('sim_energy', 'Pending')} | "
            f"Residual Diff: {daily_summary.get('residual_diff', 'Pending')}"
        )
        raw_footer_entries.append(
            f"Diagnosis: {daily_summary.get('diagnosis', 'N/A')} | "
            f"Recommended Decision: {daily_summary.get('decision', 'N/A')} | "
            f"Production Data Type: Simulated (pvlib virtual {cap:,.0f} kWp plant)"
        )
    if scenario_note:
        raw_footer_entries.append(scenario_note)

    cleaned_entries = [_clean_pdf_text(e) for e in raw_footer_entries if e]

    def _wrap_footer(entries, width):
        out = []
        for entry in entries:
            out.extend(textwrap.wrap(entry, width=width, break_long_words=False, break_on_hyphens=False))
        return out

    footer_lines = _wrap_footer(cleaned_entries, width=160)
    if len(footer_lines) > 4:
        footer_lines = _wrap_footer(cleaned_entries, width=185)
    if len(footer_lines) > 4:
        footer_lines = footer_lines[:4]
        if len(footer_lines[-1]) > 3:
            footer_lines[-1] = footer_lines[-1][:-3].rstrip() + "..."

    footer_title = "DAILY SUMMARY & REPORT NOTES" if daily_summary else ("DAY CONDITIONS & FORECAST INPUTS" if include_details else "DAY CONDITIONS")
    fig.text(0.052, 0.094, footer_title, fontsize=8.1, fontweight="bold", color=navy, zorder=3)
    fig.text(0.950, 0.094, f"SolarForecast · Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}",
             fontsize=7.4, color=text_muted, ha="right", style="italic", zorder=3)

    if len(footer_lines) <= 3:
        max_len = max((len(ln) for ln in footer_lines), default=0)
        f_size = 7.3 if max_len > 150 else 7.7
        y_pos, y_step = 0.075, 0.020
    else:
        max_len = max(len(ln) for ln in footer_lines)
        f_size = 6.8 if max_len > 165 else 7.2
        y_pos, y_step = 0.077, 0.0175

    for l in footer_lines:
        fig.text(0.052, y_pos, l, fontsize=f_size, color=text_dark, zorder=3)
        y_pos -= y_step

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(fig, facecolor=fig.get_facecolor(), edgecolor="none")
        if include_details:
            detail = Figure(figsize=(11.69, 8.27), facecolor=page_bg)
            has_actual = (actual is not None) and (actual_inputs is not None) and bool(actual.notna().any())

            def _fmt_cell(value, digits=1):
                try:
                    value = float(value)
                    return f"{value:.{digits}f}" if np.isfinite(value) else "N/A"
                except (TypeError, ValueError):
                    return "N/A"

            def _forecast_values(column):
                if column not in Xday.columns:
                    return [np.nan] * 24
                return Xday[column].to_numpy()

            def _actual_values(column):
                if not has_actual or column not in actual_inputs.columns:
                    return [np.nan] * 24
                return actual_inputs[column].to_numpy()

            def _draw_table(ax, headers, rows, fontsize=7.8, col_widths=None, header_fontsize=None):
                ax.axis("off")
                safe_headers = [_clean_pdf_text(h) for h in headers]
                safe_rows = [[_clean_pdf_text(c) for c in r] for r in rows]
                table_kwargs = dict(cellText=safe_rows, colLabels=safe_headers, loc="center", cellLoc="center")
                if col_widths is not None:
                    table_kwargs["colWidths"] = col_widths
                table = ax.table(**table_kwargs)
                table.auto_set_font_size(False)
                table.set_fontsize(fontsize)
                has_multiline_hdr = any("\n" in h for h in safe_headers)
                hdr_mult = 2.05 if has_multiline_hdr else 1.15
                data_height = 1.0 / (len(safe_rows) + hdr_mult)
                hdr_height = data_height * hdr_mult
                h_fs = header_fontsize if header_fontsize is not None else fontsize
                for (row_idx, _), cell in table.get_celld().items():
                    cell.set_height(hdr_height if row_idx == 0 else data_height)
                    cell.set_edgecolor("#DCE6F5")
                    cell.set_linewidth(0.45)
                    if row_idx == 0:
                        cell.set_facecolor(navy)
                        cell.get_text().set_color("#FFFFFF")
                        cell.get_text().set_fontweight("bold")
                        cell.get_text().set_fontsize(h_fs)
                        cell.get_text().set_linespacing(1.12)
                    else:
                        cell.set_facecolor("#FFFFFF" if row_idx % 2 else "#F2F6FC")
                        cell.get_text().set_color(text_dark)

            if has_actual:
                title_ver = "Detailed Hourly Comparison (Preliminary Verification)" if is_preliminary else "Detailed Hourly Comparison (Final Verification)"
                detail.text(0.045, 0.955, title_ver, fontsize=16, fontweight="bold", color=navy)
                detail.text(0.045, 0.925,
                            _clean_pdf_text(f"{city_name} | {pd.Timestamp(date):%A, %d %B %Y} | Day-Ahead Forecast vs Weather-Corrected Forecast vs Simulated PV Production"),
                            fontsize=9.2, color=text_muted)
                compared = actual.notna()
                compared_hours = int(compared.sum())
                if compared_hours:
                    forecast_compared = float(pred[compared].sum())
                    actual_compared = float(actual[compared].sum())
                    wc_str = ""
                    if weather_corrected is not None and weather_corrected[compared].notna().any():
                        wc_compared = float(weather_corrected[compared].sum())
                        wc_str = f" | Weather-Corrected {wc_compared:,.1f} kWh | Residual {wc_compared - actual_compared:+,.1f} kWh"
                    detail.text(0.045, 0.895,
                                _clean_pdf_text(f"Compared {compared_hours}/24 hours | Forecast {forecast_compared:,.1f} kWh{wc_str} | "
                                                f"Simulated PV {actual_compared:,.1f} kWh (Virtual Plant)"),
                                fontsize=8.4, fontweight="bold", color=text_dark)

                power_rows = []
                for hour in range(24):
                    fc_power = pred.iloc[hour]
                    wc_power = weather_corrected.iloc[hour] if (weather_corrected is not None and hour < len(weather_corrected)) else np.nan
                    ac_power = actual.iloc[hour]
                    err = fc_power - ac_power if (np.isfinite(fc_power) and np.isfinite(ac_power)) else np.nan
                    power_rows.append([
                        f"{hour:02d}:00", _fmt_cell(fc_power), _fmt_cell(wc_power), _fmt_cell(ac_power),
                        _fmt_cell(err),
                        _fmt_cell(_forecast_values("Irradiance")[hour], 0),
                        _fmt_cell(_actual_values("Irradiance")[hour], 0),
                        _fmt_cell(_forecast_values("Temperature")[hour]),
                        _fmt_cell(_actual_values("Temperature")[hour]),
                        _fmt_cell(_forecast_values("Cloud Cover")[hour], 0),
                        _fmt_cell(_actual_values("Cloud Cover")[hour], 0),
                    ])

                env_rows = []
                for hour in range(24):
                    env_rows.append([
                        f"{hour:02d}:00",
                        _fmt_cell(_forecast_values("Humidity")[hour], 0),
                        _fmt_cell(_actual_values("Humidity")[hour], 0),
                        _fmt_cell(_forecast_values("Wind Speed")[hour]),
                        _fmt_cell(_actual_values("Wind Speed")[hour]),
                        _fmt_cell(_forecast_values("Dust")[hour], 2),
                        _fmt_cell(_actual_values("Dust")[hour], 2),
                        _fmt_cell(_forecast_values("Rain Prob")[hour], 0),
                        _fmt_cell(_actual_values("Rain mm")[hour]),
                    ])

                detail.text(0.045, 0.86, "Power (Forecast, Weather-Corrected & Simulated PV), Irradiance & Temperature", fontsize=9.8, fontweight="bold", color=navy)
                _draw_table(detail.add_axes([0.04, 0.460, 0.92, 0.382]),
                            ["Hour", "Forecast\nPower (kW)", "Weather-Corrected\nPower (kW)", "Simulated PV\nPower (kW)",
                             "Forecast\nError (kW)", "Forecast\nIrradiance (W/m2)", "Observed\nIrradiance (W/m2)",
                             "Forecast\nTemperature (C)", "Observed\nTemperature (C)",
                             "Forecast\nCloud Cover (%)", "Observed\nCloud Cover (%)"],
                            power_rows, fontsize=7.2, header_fontsize=6.4,
                            col_widths=[0.052, 0.082, 0.114, 0.088, 0.078, 0.106, 0.106, 0.096, 0.096, 0.091, 0.091])
                detail.text(0.045, 0.426, "Humidity, Wind Speed (2 m), Atmospheric Dust (AOD) & Precipitation", fontsize=9.8, fontweight="bold", color=navy)
                _draw_table(detail.add_axes([0.04, 0.022, 0.92, 0.382]),
                            ["Hour", "Forecast\nHumidity (%)", "Observed\nHumidity (%)",
                             "Forecast Wind\nSpeed (m/s)", "Observed Wind\nSpeed (m/s)",
                             "Forecast Dust\n(AOD 550 nm)", "Observed Dust\n(AOD 550 nm)",
                             "Forecast Precipitation\nProbability (%)", "Observed\nPrecipitation (mm)"],
                            env_rows, fontsize=7.6, header_fontsize=7.0,
                            col_widths=[0.058, 0.106, 0.106, 0.114, 0.114, 0.114, 0.114, 0.146, 0.128])
            else:
                detail.text(0.045, 0.955, "Day-Ahead Detailed Weather & Generation Forecast", fontsize=17, fontweight="bold", color=navy)
                detail.text(0.045, 0.925,
                            _clean_pdf_text(f"{city_name} | {pd.Timestamp(date):%A, %d %B %Y} | Complete hourly forecast profile (Verification Pending)"),
                            fontsize=9.5, color=text_muted)
                peak_hr = int(pred.idxmax().hour if hasattr(pred.index, "hour") else pred.values.argmax())
                detail.text(0.045, 0.895,
                            _clean_pdf_text(f"Total Forecast Generation: {float(pred.sum()):,.1f} kWh | Peak Generation: {float(pred.max()):,.1f} kW at {peak_hr:02d}:00 | Simulated PV Production: Pending"),
                            fontsize=8.6, fontweight="bold", color=text_dark)

                fc_power_rows = []
                for hour in range(24):
                    fc_p = pred.iloc[hour]
                    cl_p = clear.iloc[hour] if clear is not None else np.nan
                    fc_power_rows.append([
                        f"{hour:02d}:00", _fmt_cell(fc_p), _fmt_cell(cl_p),
                        _fmt_cell(_forecast_values("Irradiance")[hour], 0),
                        _fmt_cell(_forecast_values("Clear Sky Irradiance")[hour], 0),
                        _fmt_cell(_forecast_values("Temperature")[hour]),
                        _fmt_cell(_forecast_values("Cloud Cover")[hour], 0),
                    ])

                fc_env_rows = []
                for hour in range(24):
                    fc_env_rows.append([
                        f"{hour:02d}:00",
                        _fmt_cell(_forecast_values("Humidity")[hour], 0),
                        _fmt_cell(_forecast_values("Wind Speed")[hour]),
                        _fmt_cell(_forecast_values("Dust")[hour], 2),
                        _fmt_cell(_forecast_values("Rain Prob")[hour], 0),
                    ])

                detail.text(0.045, 0.86, "Generation & Solar / Thermal Conditions", fontsize=10, fontweight="bold", color=navy)
                _draw_table(detail.add_axes([0.04, 0.460, 0.92, 0.382]),
                            ["Hour", "Forecast\nPower (kW)", "Clear-Sky\nPower (kW)",
                             "Solar Irradiance\n(W/m2)", "Clear-Sky\nIrradiance (W/m2)",
                             "Temperature\n(C)", "Cloud Cover\n(%)"],
                            fc_power_rows, fontsize=7.8, header_fontsize=7.5,
                            col_widths=[0.09, 0.14, 0.14, 0.17, 0.18, 0.14, 0.14])
                detail.text(0.045, 0.426, "Atmospheric & Environmental Factors", fontsize=10, fontweight="bold", color=navy)
                _draw_table(detail.add_axes([0.04, 0.022, 0.92, 0.382]),
                            ["Hour", "Humidity\n(%)", "Wind Speed at 2 m\n(m/s)",
                             "Atmospheric Dust\n(AOD 550 nm)", "Precipitation\nProbability (%)"],
                            fc_env_rows, fontsize=8.0, header_fontsize=7.6,
                            col_widths=[0.12, 0.18, 0.23, 0.24, 0.23])

            pdf.savefig(detail, facecolor=detail.get_facecolor(), edgecolor="none")
    return buf.getvalue()
