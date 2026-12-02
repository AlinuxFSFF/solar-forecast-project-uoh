"""
Weather-forecast inputs for the day-ahead (next 24 h) PV forecast and sequential verification.

Source: Open-Meteo (free, no API key)
  - Weather forecast   : https://api.open-meteo.com/v1/forecast
  - Previous-day runs  : https://previous-runs-api.open-meteo.com/v1/forecast
  - Aerosols (dust)    : https://air-quality-api.open-meteo.com/v1/air-quality (CAMS aerosol optical depth)
"""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
DATA_FILE = BASE / "solar_cleaned.csv"
LAT, LON = 27.5114, 41.6907
TZ = "Asia/Riyadh"                               # Saudi Arabia time zone (UTC+3), also used by Hail
WIND_10M_TO_2M = (2.0 / 10.0) ** 0.143          # power law, NASA WS2M is at 2 m, Open-Meteo at 10 m

FC_URL = "https://api.open-meteo.com/v1/forecast"
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_VARS = "shortwave_radiation,temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover"
FEATURES = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover",
            "Wind Speed", "Dust", "Hour", "Day of Year"]


# ------------------------------------------------------------------ HTTP
def _get_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "SolarForecast/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _hourly_frame(js):
    h = js["hourly"]
    idx = pd.to_datetime(h.pop("time"))
    return pd.DataFrame(h, index=idx).apply(pd.to_numeric, errors="coerce")


def _query(base, extra):
    return f"{base}?latitude={LAT}&longitude={LON}&timezone={TZ}" + extra


# ------------------------------------------------------------------ Climatology (from NASA 2024-2025 training data)
def clear_sky_climatology(df=None):
    """Mean NASA clear-sky irradiance per (day of year, hour), smoothed over +-7 days across 2024-2025."""
    if df is None:
        df = pd.read_csv(DATA_FILE, parse_dates=["Datetime"], index_col="Datetime")
    tab = df.groupby([np.minimum(df.index.dayofyear, 365), df.index.hour])["Clear Sky Irradiance"].mean().unstack()
    tab = tab.reindex(range(1, 366)).interpolate(limit_direction="both")
    ext = pd.concat([tab.iloc[-7:], tab, tab.iloc[:7]])                    # circular smoothing
    tab = ext.rolling(15, center=True, min_periods=1).mean().iloc[7:-7]
    return tab.reindex(columns=range(24)).fillna(0.0)


def _to_features(w, aod, clim):
    """Open-Meteo hourly frames -> model features aligned to NASA POWER [H, H+1) conventions (Hail local time).
    - Preceding-hour integrated variables (shortwave_radiation, precipitation, precipitation_probability):
      Open-Meteo value at H+1 covers [H, H+1).
    - Instantaneous variables (temperature_2m, relative_humidity_2m, cloud_cover, wind_speed_10m, AOD):
      midpoint mean (value[H] + value[H+1]) / 2 over [H, H+1).
    - Wind speed at 10 m (m/s) is scaled to 2 m height using the Hellmann power law (2/10)^0.143 to match NASA WS2M."""
    nxt = w.shift(-1)
    out = pd.DataFrame(index=w.index)
    out["Irradiance"] = nxt["shortwave_radiation"]
    out["Temperature"] = (w["temperature_2m"] + nxt["temperature_2m"]) / 2
    out["Humidity"] = ((w["relative_humidity_2m"] + nxt["relative_humidity_2m"]) / 2).clip(0, 100)
    out["Cloud Cover"] = ((w["cloud_cover"] + nxt["cloud_cover"]) / 2).clip(0, 100)
    out["Wind Speed"] = ((w["wind_speed_10m"] + nxt["wind_speed_10m"]) / 2 * WIND_10M_TO_2M).clip(lower=0)
    a = aod["aerosol_optical_depth"].reindex(w.index).interpolate(limit_direction="both")
    out["Dust"] = ((a + a.shift(-1).fillna(a)) / 2).clip(lower=0)
    out["Hour"] = out.index.hour
    out["Day of Year"] = out.index.dayofyear
    doy = np.minimum(np.asarray(out.index.dayofyear), 365)
    out["Clear Sky Irradiance"] = clim.values[doy - 1, out.index.hour]
    # Irradiance only where the sun is up (clear-sky climatology > 0)
    out.loc[out["Clear Sky Irradiance"] <= 0, "Irradiance"] = 0.0
    if "precipitation_probability" in w.columns:
        out["Rain Prob"] = nxt["precipitation_probability"].fillna(w["precipitation_probability"]).fillna(0.0).clip(0.0, 100.0)
    else:
        out["Rain Prob"] = 0.0
    if "precipitation" in w.columns:
        out["Rain mm"] = nxt["precipitation"].fillna(w["precipitation"]).fillna(0.0).clip(lower=0.0)
    else:
        out["Rain mm"] = 0.0
    out.index.name = "Datetime"
    valid = out[FEATURES].notna().all(axis=1)
    return out.loc[valid, FEATURES + ["Rain Prob", "Rain mm"]]


# ------------------------------------------------------------------ Public API
def fetch_tomorrow(clim=None, today=None):
    """Hourly model inputs for tomorrow (Hail) from Open-Meteo Weather API + Air Quality API.
    Returns (DataFrame with 24 rows, info dict)."""
    clim = clear_sky_climatology() if clim is None else clim
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() if today is None else pd.Timestamp(today)
    tomorrow = today + pd.Timedelta(days=1)
    w = _hourly_frame(_get_json(_query(FC_URL, f"&hourly={WEATHER_VARS},{RAIN_VARS}&forecast_days=3&wind_speed_unit=ms")))
    aq = _hourly_frame(_get_json(_query(AQ_URL, "&hourly=aerosol_optical_depth&forecast_days=3")))
    feats = _to_features(w, aq, clim)
    day = feats.loc[tomorrow: tomorrow + pd.Timedelta(hours=23)]
    if len(day) != 24:
        raise RuntimeError(f"Weather forecast for {tomorrow:%Y-%m-%d} is incomplete ({len(day)} hours).")
    info = {"source": "Open-Meteo Weather API + Open-Meteo Air Quality API (CAMS AOD)",
            "fetched_at": pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M"), "date": tomorrow}
    return day, info


RAIN_VARS = "precipitation,precipitation_probability"


def fetch_rain_outlook(date):
    """Hourly precipitation forecast for `date` (local time) from Open-Meteo: precipitation (mm) and probability (%).
    Used for alerts only — precipitation is not a model input; its effect reaches the model through irradiance/cloud cover."""
    d = pd.Timestamp(date).normalize()
    s = d.strftime("%Y-%m-%d")
    e = (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    w = _hourly_frame(_get_json(_query(FC_URL, f"&hourly={RAIN_VARS}&start_date={s}&end_date={e}")))
    nxt = w.shift(-1)
    aligned = pd.DataFrame(index=w.index)
    aligned["precipitation"] = nxt["precipitation"].fillna(w["precipitation"]).fillna(0.0).clip(lower=0.0)
    aligned["precipitation_probability"] = nxt["precipitation_probability"].fillna(w["precipitation_probability"]).fillna(0.0).clip(0.0, 100.0)
    return aligned.loc[d: d + pd.Timedelta(hours=23)]


def fetch_day_actuals(date, clim=None):
    """Fetches observed/analysis hourly weather for `date` (Hail) from Open-Meteo to compute simulated PV production."""
    clim = clear_sky_climatology() if clim is None else clim
    d = pd.Timestamp(date).normalize()
    s_str = d.strftime("%Y-%m-%d")
    e_str = (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    w = _hourly_frame(_get_json(_query(FC_URL, f"&hourly={WEATHER_VARS},{RAIN_VARS}&start_date={s_str}&end_date={e_str}&wind_speed_unit=ms")))
    aq = _hourly_frame(_get_json(_query(AQ_URL, f"&hourly=aerosol_optical_depth&start_date={s_str}&end_date={e_str}")))
    feats = _to_features(w, aq, clim)
    day = feats.loc[d: d + pd.Timedelta(hours=23)]
    if len(day) != 24:
        raise RuntimeError(f"Observed weather for {d:%Y-%m-%d} is incomplete ({len(day)} hours).")
    return day


def fetch_past_day_forecast_and_actual(date, clim=None):
    """For a day <= today: (X_forecast, X_actual) from Open-Meteo Previous-Runs API.
    X_forecast = weather forecast issued ONE DAY EARLIER (`*_previous_day1`),
    X_actual   = observed analysis weather of `date`."""
    clim = clear_sky_climatology() if clim is None else clim
    d = pd.Timestamp(date).normalize()
    s_str, e_str = d.strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    names = (WEATHER_VARS + "," + RAIN_VARS).split(",")
    hourly = ",".join(names + [f"{n}_previous_day1" for n in names])
    w = _hourly_frame(_get_json(_query(PREV_RUNS_URL, f"&hourly={hourly}&start_date={s_str}&end_date={e_str}"
                                                      f"&wind_speed_unit=ms")))
    aq = _hourly_frame(_get_json(_query(AQ_URL, f"&hourly=aerosol_optical_depth&start_date={s_str}&end_date={e_str}")))
    w_fc = w[[f"{n}_previous_day1" for n in names]].rename(columns=lambda c: c.replace("_previous_day1", ""))
    w_obs = w[names]
    out = []
    for frame in (w_fc, w_obs):
        day = _to_features(frame, aq, clim).loc[d: d + pd.Timedelta(hours=23)]
        if len(day) != 24:
            raise RuntimeError(f"Weather data for {d:%Y-%m-%d} is incomplete ({len(day)} hours).")
        out.append(day)
    return out[0], out[1]


if __name__ == "__main__":
    d, i = fetch_tomorrow()
    print(i)
    print(d.round(2).to_string())
