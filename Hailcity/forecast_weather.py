"""
Weather-forecast inputs for the day-ahead (next 24 h) PV forecast and sequential verification.

Primary source: Open-Meteo (free, no API key)
  - Weather forecast   : https://api.open-meteo.com/v1/forecast
  - Previous-day runs  : https://previous-runs-api.open-meteo.com/v1/forecast
  - Aerosols (dust)    : https://air-quality-api.open-meteo.com/v1/air-quality (CAMS aerosol optical depth)

Secondary live fallback (used only if Open-Meteo is unreachable or rate-limited):
  - MET Norway         : https://api.met.no/weatherapi/locationforecast/2.0/compact
"""
import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
DATA_FILE = BASE / "solar_cleaned.csv"
CITY_NAME = "Hail"
LAT, LON = 27.5114, 41.6907
TZ = "Asia/Riyadh"                               # Saudi Arabia time zone (UTC+3), also used by Hail
WIND_10M_TO_2M = (2.0 / 10.0) ** 0.143          # power law, NASA WS2M is at 2 m, Open-Meteo/MET at 10 m

FC_URL = "https://api.open-meteo.com/v1/forecast"
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
METNO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
WEATHER_VARS = "shortwave_radiation,temperature_2m,relative_humidity_2m,wind_speed_10m,cloud_cover"
RAIN_VARS = "precipitation,precipitation_probability"
FEATURES = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover",
            "Wind Speed", "Dust", "Hour", "Day of Year"]

_DUST_CLIM_CACHE = None
_DEFAULT_DUST = 0.30


# ------------------------------------------------------------------ HTTP
def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get_json(url, timeout=25, retries=3, user_agent="SolarForecast/1.0 (https://github.com/solarforecast)"):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
    )
    ctx = _ssl_context()
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body_snippet = ""
            try:
                body_snippet = e.read().decode("utf-8", errors="ignore")[:180].strip()
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {body_snippet or e.reason}")
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait_s = min(float(retry_after), 8.0) if retry_after else (1.5 * (attempt + 1))
                except (TypeError, ValueError):
                    wait_s = 1.5 * (attempt + 1)
                time.sleep(wait_s)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise last_err
    raise last_err


def _hourly_frame(js):
    h = dict(js["hourly"])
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


def _seasonal_dust_series(index):
    """Honest seasonal NASA dust (AOD) fallback by day-of-year, used only if CAMS Air Quality API fails."""
    global _DUST_CLIM_CACHE
    if _DUST_CLIM_CACHE is None:
        try:
            df = pd.read_csv(DATA_FILE, usecols=["Datetime", "Dust"], parse_dates=["Datetime"], index_col="Datetime")
            s = df.groupby(np.minimum(df.index.dayofyear, 365))["Dust"].mean()
            s = s.reindex(range(1, 366)).interpolate(limit_direction="both")
            ext = pd.concat([s.iloc[-7:], s, s.iloc[:7]])
            _DUST_CLIM_CACHE = ext.rolling(15, center=True, min_periods=1).mean().iloc[7:-7].fillna(_DEFAULT_DUST)
        except Exception:
            _DUST_CLIM_CACHE = pd.Series(_DEFAULT_DUST, index=range(1, 366))
    doy = np.minimum(np.asarray(index.dayofyear), 365)
    vals = _DUST_CLIM_CACHE.reindex(doy).to_numpy(dtype=float)
    vals = np.where(np.isfinite(vals), vals, _DEFAULT_DUST)
    return pd.Series(vals, index=index, name="aerosol_optical_depth")


def _try_fetch_aod(extra, target_index):
    """Fetch CAMS AOD from Open-Meteo Air Quality API; returns (DataFrame, is_live_bool)."""
    try:
        aq = _hourly_frame(_get_json(_query(AQ_URL, extra), timeout=20, retries=2))
        if "aerosol_optical_depth" in aq.columns and aq["aerosol_optical_depth"].notna().any():
            return aq, True
    except Exception:
        pass
    return pd.DataFrame({"aerosol_optical_depth": _seasonal_dust_series(target_index)}), False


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
    if aod is not None and "aerosol_optical_depth" in aod.columns and aod["aerosol_optical_depth"].notna().any():
        a = aod["aerosol_optical_depth"].reindex(w.index).interpolate(limit_direction="both")
    else:
        a = _seasonal_dust_series(w.index)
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


def _fetch_tomorrow_metno(clim, tomorrow):
    """Secondary real live forecast from MET Norway Locationforecast 2.0 (ECMWF/ICON).
    Used only when Open-Meteo is unreachable or rate-limited (e.g. HTTP 429 on shared cloud IPs)."""
    url = f"{METNO_URL}?lat={LAT:.4f}&lon={LON:.4f}"
    js = _get_json(url, timeout=20, retries=2)
    rows = []
    for item in js["properties"]["timeseries"]:
        ts_local = pd.Timestamp(item["time"]).tz_convert(TZ).tz_localize(None)
        det = item["data"]["instant"]["details"]
        rain_mm = 0.0
        n1 = item["data"].get("next_1_hours")
        n6 = item["data"].get("next_6_hours")
        if n1 and "details" in n1 and "precipitation_amount" in n1["details"]:
            rain_mm = float(n1["details"]["precipitation_amount"])
        elif n6 and "details" in n6 and "precipitation_amount" in n6["details"]:
            rain_mm = float(n6["details"]["precipitation_amount"]) / 6.0
        rows.append({
            "Datetime": ts_local,
            "Temperature": float(det.get("air_temperature", np.nan)),
            "Humidity": float(det.get("relative_humidity", np.nan)),
            "Wind Speed": float(det.get("wind_speed", np.nan)) * WIND_10M_TO_2M,
            "Cloud Cover": float(det.get("cloud_area_fraction", 0.0)),
            "Rain mm": max(0.0, rain_mm),
        })
    df = pd.DataFrame(rows).drop_duplicates(subset=["Datetime"]).set_index("Datetime").sort_index()
    target_idx = pd.date_range(tomorrow, periods=24, freq="h", name="Datetime")
    full_idx = df.index.union(target_idx).sort_values()
    df = df.reindex(full_idx).interpolate(method="time", limit_direction="both").reindex(target_idx)

    aq, aod_live = _try_fetch_aod("&hourly=aerosol_optical_depth&forecast_days=3", target_idx)
    a = aq["aerosol_optical_depth"].reindex(target_idx).interpolate(limit_direction="both")

    out = pd.DataFrame(index=target_idx)
    doy = np.minimum(np.asarray(target_idx.dayofyear), 365)
    cs = clim.values[doy - 1, target_idx.hour]
    cloud = df["Cloud Cover"].clip(0.0, 100.0).to_numpy(dtype=float)
    # Kasten-Czeplak (1980) clear-sky cloud attenuation model
    transmittance = np.clip(1.0 - 0.75 * ((cloud / 100.0) ** 3.4), 0.15, 1.0)
    irr = np.where(cs > 0.0, cs * transmittance, 0.0)

    out["Irradiance"] = irr
    out["Clear Sky Irradiance"] = cs
    out["Temperature"] = df["Temperature"]
    out["Humidity"] = df["Humidity"].clip(0.0, 100.0)
    out["Cloud Cover"] = cloud
    out["Wind Speed"] = df["Wind Speed"].clip(lower=0.0)
    out["Dust"] = a.clip(lower=0.0).to_numpy(dtype=float)
    out["Hour"] = target_idx.hour
    out["Day of Year"] = target_idx.dayofyear
    out["Rain mm"] = df["Rain mm"].fillna(0.0).clip(lower=0.0)
    out["Rain Prob"] = np.where(out["Rain mm"] > 0.05, np.clip(40.0 + 25.0 * out["Rain mm"], 40.0, 90.0), 0.0)

    valid = out[FEATURES].notna().all(axis=1)
    day = out.loc[valid, FEATURES + ["Rain Prob", "Rain mm"]]
    if len(day) != 24:
        raise RuntimeError(f"MET Norway forecast for {tomorrow:%Y-%m-%d} is incomplete ({len(day)} hours).")
    aod_tag = "CAMS AOD" if aod_live else "AOD seasonal fallback"
    info = {
        "provider": "met-no",
        "aod_live": aod_live,
        "source": f"MET Norway live forecast for {CITY_NAME} (Open-Meteo fallback · {aod_tag})",
        "fetched_at": pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M"),
        "date": tomorrow,
    }
    return day, info


# ------------------------------------------------------------------ Public API
def fetch_tomorrow(clim=None, today=None):
    """Hourly model inputs for tomorrow (Hail) from Open-Meteo Weather API + Air Quality API,
    with automatic MET Norway live fallback if Open-Meteo is unreachable or rate-limited.
    Returns (DataFrame with 24 rows, info dict)."""
    clim = clear_sky_climatology() if clim is None else clim
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() if today is None else pd.Timestamp(today)
    tomorrow = today + pd.Timedelta(days=1)

    om_err = None
    try:
        w = _hourly_frame(_get_json(_query(FC_URL, f"&hourly={WEATHER_VARS},{RAIN_VARS}&forecast_days=3&wind_speed_unit=ms")))
        aq, aod_live = _try_fetch_aod("&hourly=aerosol_optical_depth&forecast_days=3", w.index)
        feats = _to_features(w, aq, clim)
        day = feats.loc[tomorrow: tomorrow + pd.Timedelta(hours=23)]
        if len(day) != 24:
            raise RuntimeError(f"Weather forecast for {tomorrow:%Y-%m-%d} is incomplete ({len(day)} hours).")
        source_lbl = (
            f"Open-Meteo weather forecast for {CITY_NAME}"
            if aod_live
            else f"Open-Meteo weather forecast for {CITY_NAME} (AOD seasonal fallback)"
        )
        info = {
            "provider": "open-meteo",
            "aod_live": aod_live,
            "source": source_lbl,
            "fetched_at": pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M"),
            "date": tomorrow,
        }
        return day, info
    except Exception as e:
        om_err = e

    # Secondary genuine live weather API fallback (MET Norway Locationforecast 2.0)
    try:
        return _fetch_tomorrow_metno(clim, tomorrow)
    except Exception as met_err:
        raise RuntimeError(f"Open-Meteo ({om_err}) | MET Norway ({met_err})")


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
    aq, _ = _try_fetch_aod(f"&hourly=aerosol_optical_depth&start_date={s_str}&end_date={e_str}", w.index)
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
    aq, _ = _try_fetch_aod(f"&hourly=aerosol_optical_depth&start_date={s_str}&end_date={e_str}", w.index)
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
