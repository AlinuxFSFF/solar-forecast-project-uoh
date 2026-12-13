"""
SolarForecast web app (Streamlit) — run with:  streamlit run app.py
Pages: Login, Dashboard, Forecast, Verification, Alerts, Reports, Settings.
Design follows the supplied High-Fidelity mock-ups (navy sidebar, KPI cards, forecast module).
"""
import hashlib
import hmac
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import solar_core as sc
import forecast_weather as fw

NAVY, BLUE, BG, BORDER, FIELD = "#1C2F5E", "#2B6CC4", "#F7F9FC", "#C9D8EE", "#EBF3FC"
ORANGE, GREEN, RED = "#B8620A", "#1E7B4C", "#C0392B"
STATE_COLORS = {"green": GREEN, "orange": ORANGE, "red": RED}

st.set_page_config(page_title="SolarForecast", page_icon="☀️", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ Authentication (demo)
DEMO_USER = os.environ.get("SOLAR_APP_USER", "admin")
DEMO_PASSWORD = os.environ.get("SOLAR_APP_PASSWORD", "admin")
DEV_SKIP_LOGIN = os.environ.get("SOLAR_DEV_SKIP_LOGIN") == "1"      # for local UI testing only


def _digest(s):
    return hashlib.sha256(s.encode("utf-8")).digest()


def check_login(email, password):
    return hmac.compare_digest(_digest(email.strip().lower()), _digest(DEMO_USER.lower())) and \
        hmac.compare_digest(_digest(password), _digest(DEMO_PASSWORD))


# ------------------------------------------------------------------ Styling
CSS = f"""
<style>
.stApp {{ background:{BG}; }}
header[data-testid="stHeader"] {{ display:none; }}
footer {{ visibility:hidden; }}
.block-container {{ padding-top:1.1rem; padding-bottom:1rem; max-width:1550px; }}
h1,h2,h3,h4 {{ color:{NAVY}; }}

section[data-testid="stSidebar"] {{ background:{NAVY}; }}
section[data-testid="stSidebar"] button {{ background:transparent; border:none; color:{BORDER};
    justify-content:flex-start; height:46px; border-radius:2px; box-shadow:none; }}
section[data-testid="stSidebar"] button:hover {{ background:rgba(255,255,255,0.08); color:white; }}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{ background:{BLUE}; color:white; }}
section[data-testid="stSidebar"] button p {{ font-size:15px; }}

[class*="st-key-card"] {{ background:white; border:1px solid {BORDER}; padding:1.15rem 1.35rem; border-radius:3px; margin-bottom:.85rem; box-sizing:border-box; }}
.st-key-card_chart {{ padding:1.4rem 1.6rem; min-height:600px; }}
.st-key-card_reports_head {{ padding:.85rem 1.35rem; min-height:60px; justify-content:center; }}
.st-key-card_reports_head [data-testid="stMarkdownContainer"] {{ margin-bottom:0 !important; }}
.st-key-card_reports_date {{ padding:.45rem .65rem; min-height:60px; justify-content:center; }}
.st-key-card_ver_head {{ padding:.85rem 1.35rem; min-height:82px; justify-content:center; }}
.st-key-card_ver_head [data-testid="stMarkdownContainer"],
.st-key-card_ver_head [data-testid="stMarkdownContainer"] p {{ margin-bottom:0 !important; }}
.st-key-card_ver_date {{ padding:.55rem .9rem; min-height:82px; justify-content:center; }}
.st-key-card_ver_date [data-testid="stWidgetLabel"] {{ min-height:0 !important; margin-bottom:.25rem !important; }}
.st-key-card_ver_date [data-testid="stWidgetLabel"] p {{ font-size:.78rem !important; font-weight:600 !important; color:#6B7C99 !important; line-height:1.2 !important; }}
.st-key-login_brand {{ background:{NAVY}; border:1px solid {BORDER}; min-height:560px; padding:2rem;
    display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; }}
.st-key-login_form {{ background:white; border:1px solid {BORDER}; min-height:560px; padding:2.2rem 2.6rem; }}

div[data-baseweb="input"], div[data-baseweb="base-input"] {{ background:{FIELD} !important; border-color:{BORDER} !important; }}
div[data-baseweb="input"] input {{ background:transparent !important; }}
.stForm {{ border:none !important; padding:0 !important; }}
.stApp button[data-testid="stBaseButton-primaryFormSubmit"],
.stApp button[data-testid="stBaseButton-primary"] {{ background:{NAVY}; color:white; border:none; height:48px; font-weight:700; border-radius:2px; }}
.stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{ background:{BLUE}; color:white; }}

.kpi {{ background:white; border:1px solid {BORDER}; padding:.95rem 1.05rem .85rem 1.05rem; border-radius:2px;
    min-height:115px; display:flex; flex-direction:column; justify-content:space-between; margin-bottom:.85rem; }}
.kpi .v {{ font-size:1.35rem; font-weight:700; color:{NAVY}; line-height:1.25; word-break:break-word; }}
.kpi .row {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:baseline;
    gap:.15rem .5rem; margin-top:.45rem; font-size:.86rem; color:#6B7C99; }}
.kpi .row b {{ font-weight:700; }}
.kpi .sub {{ margin-top:.2rem; font-size:.84rem; font-weight:700; line-height:1.25; word-break:break-word; }}
.kpi .lbl {{ margin-top:.35rem; font-size:.86rem; color:#6B7C99; }}
.hdr {{ display:flex; justify-content:space-between; align-items:center; gap:.5rem 1.25rem; flex-wrap:wrap; }}
.hdr .t {{ font-size:1.25rem; font-weight:700; color:{NAVY}; line-height:1.25; }}
.hdr .s {{ color:#6B7C99; font-size:.95rem; line-height:1.35; }}
.ver-hdr {{ display:flex; flex-direction:column; gap:.42rem; width:100%; }}
.ver-hdr-top {{ display:flex; justify-content:space-between; align-items:center; gap:.4rem 1rem; flex-wrap:wrap; }}
.ver-hdr-title {{ font-size:1.2rem; font-weight:700; color:{NAVY}; line-height:1.25; }}
.ver-hdr-badge {{ display:inline-flex; align-items:center; padding:3px 11px; border-radius:12px; font-size:.80rem; font-weight:700; line-height:1.3; white-space:nowrap; }}
.ver-hdr-meta {{ display:flex; flex-wrap:wrap; align-items:center; gap:.25rem .65rem; font-size:.88rem; color:#6B7C99; line-height:1.4; }}
.ver-hdr-meta .item {{ display:inline-flex; align-items:center; gap:.3rem; white-space:nowrap; }}
.ver-hdr-meta .item b {{ color:{NAVY}; font-weight:700; }}
.ver-hdr-meta .sep {{ color:{BORDER}; font-weight:700; user-select:none; }}
.card-title {{ font-size:1.05rem; font-weight:700; color:{NAVY}; margin-bottom:.55rem; }}
.alert-item {{ display:flex; gap:.8rem; align-items:flex-start; padding:.65rem 0; border-bottom:1px solid {BORDER}; line-height:1.45; }}
.alert-item:last-child {{ border-bottom:none; }}
.alert-item .ic {{ font-size:1.4rem; }}
.alert-item .tx {{ font-size:.92rem; color:#44556F; }}
.alert-item .tt {{ font-weight:700; }}
.badge {{ display:inline-block; padding:3px 12px; border-radius:12px; font-size:.80rem; font-weight:600; }}
.small {{ color:#6B7C99; font-size:.85rem; }}

/* Always-visible, crisp, color-coded Plotly chart toolbar (modebar) */
.js-plotly-plot .plotly .modebar-container {{
    opacity:1 !important;
    visibility:visible !important;
    top:6px !important;
    right:4px !important;
}}
.js-plotly-plot .plotly .modebar {{
    background:#FFFFFF !important;
    border:none !important;
    border-radius:0 !important;
    padding:0 !important;
    box-shadow:none !important;
    opacity:1 !important;
}}
.js-plotly-plot .plotly .modebar-group {{
    background:transparent !important;
    padding:0 2px !important;
}}
.js-plotly-plot .plotly .modebar-btn {{
    opacity:1 !important;
    padding:2px 3px !important;
    border-radius:4px !important;
    transition:background 0.15s ease, transform 0.15s ease;
}}
.js-plotly-plot .plotly .modebar-btn:hover {{
    background:#F4F6FA !important;
    transform:scale(1.12);
}}
.js-plotly-plot .plotly .modebar-btn svg {{ width:18.5px !important; height:18.5px !important; }}
.js-plotly-plot .plotly .modebar-btn[data-title*="Download"] path {{ fill:#2B6CC4 !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="zoom"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Zoom"] path {{ fill:#1C2F5E !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="pan"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Pan"] path {{ fill:#0F766E !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="in"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Zoom in"] path {{ fill:#1E7B4C !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="out"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Zoom out"] path {{ fill:#C0392B !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="auto"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Autoscale"] path {{ fill:#6D28D9 !important; }}
.js-plotly-plot .plotly .modebar-btn[data-val="reset"] path,
.js-plotly-plot .plotly .modebar-btn[data-title="Reset axes"] path {{ fill:#B8620A !important; }}
.js-plotly-plot .plotly .modebar-btn[data-title*="Fullscreen"] path {{ fill:#0284C7 !important; }}
.js-plotly-plot .plotly .modebar-btn[data-title*="Box"] path,
.js-plotly-plot .plotly .modebar-btn[data-title*="Lasso"] path {{ fill:#475569 !important; }}
.js-plotly-plot .plotly .modebar-btn.active {{
    background:#F4F6FA !important;
    box-shadow:none !important;
}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ Data / model (cached)
@st.cache_data(show_spinner="Loading NASA POWER 2024–2025 training dataset...")
def get_full_data():
    return sc.load_dataset()


@st.cache_resource(show_spinner="Loading forecasting model...")
def get_model():
    return sc.load_model()


@st.cache_data(show_spinner=False)
def get_clear_sky_clim():
    return fw.clear_sky_climatology(get_full_data())


@st.cache_data(show_spinner=False)
def get_daily_params_table():
    return sc.daily_params_table(get_full_data())


@st.cache_data(show_spinner=False)
def get_decision_thresholds(tomorrow_str):
    return sc.historical_decision_thresholds(get_full_data(), date=pd.Timestamp(tomorrow_str))


@st.cache_data(show_spinner=False)
def get_seasonal_ranges(day_str):
    return sc.seasonal_ranges(get_daily_params_table(), pd.Timestamp(day_str))


@st.cache_data(ttl=1800, show_spinner="Fetching tomorrow's weather forecast for Munich...")
def get_tomorrow_weather(today_str):
    return fw.fetch_tomorrow(get_clear_sky_clim(), today=today_str)


def munich_today():
    return pd.Timestamp.now(tz=fw.TZ).tz_localize(None).normalize()


@st.cache_data(ttl=1800, show_spinner=False)
def get_rain_outlook(date_str):
    """Hourly Open-Meteo rain forecast for one day (None if unavailable)."""
    try:
        return fw.fetch_rain_outlook(date_str)
    except Exception:
        return None


def rain_cols(date, X=None):
    """Rain-alert columns (max probability %, total mm, rain window) for `date`; NaN if the rain forecast is unavailable."""
    rain_df = None
    if X is not None and "Rain Prob" in X.columns and "Rain mm" in X.columns:
        rain_df = pd.DataFrame({
            "precipitation": pd.to_numeric(X["Rain mm"], errors="coerce").fillna(0.0),
            "precipitation_probability": pd.to_numeric(X["Rain Prob"], errors="coerce").fillna(0.0),
        }, index=X.index)
    else:
        rain_df = get_rain_outlook(pd.Timestamp(date).strftime("%Y-%m-%d"))
    s = sc.rain_summary(rain_df)
    return {"Rain Prob %": [s["prob"] if s else np.nan],
            "Rain mm": [s["mm"] if s else np.nan],
            "Rain Window": [s["window"] if s else ""]}


def tomorrow_weather(ctx, force=False):
    """(hourly inputs for tomorrow, source text, live?) — live forecast, or NASA climatology if offline."""
    fail_ts = st.session_state.get("_wx_fail_ts", 0.0)
    if force:
        get_tomorrow_weather.clear()
        _sync_sequential_log_cached.clear()
        st.session_state.pop("_wx_fail_ts", None)
        st.session_state.pop("_wx_fail_msg", None)
    elif fail_ts and (time.time() - fail_ts) < 60.0:
        X = sc.climatology_day(get_full_data(), ctx.tomorrow)
        err_hint = st.session_state.get("_wx_fail_msg", "")
        suffix = f" ({err_hint})" if err_hint else ""
        return X, f"Typical weather for this season (NASA climatology) — live forecast unavailable{suffix}", False
    try:
        X, info = get_tomorrow_weather(str(ctx.today.date()))
        st.session_state.pop("_wx_fail_ts", None)
        st.session_state.pop("_wx_fail_msg", None)
        src_base = info.get("source") or "Open-Meteo weather forecast for Munich"
        return X, f"{src_base} (fetched {info['fetched_at']})", True
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        print(f"[SolarForecast] Live weather fetch failed: {err_str}", file=sys.stderr, flush=True)
        short_err = str(exc).split("\n")[0][:90]
        st.session_state["_wx_fail_ts"] = time.time()
        st.session_state["_wx_fail_msg"] = short_err
        X = sc.climatology_day(get_full_data(), ctx.tomorrow)
        return X, f"Typical weather for this season (NASA climatology) — live forecast unavailable ({short_err})", False


def context():
    full_df = get_full_data()
    model, meta = get_model()
    daily_tbl = get_daily_params_table()
    dust_thr = float(daily_tbl["dust"].quantile(sc.DUST_PERCENTILE))
    m = meta.get("metrics", {})
    backtest = {
        "accuracy": float(m.get("accuracy_pct", 92.5)),
        "mae": float(m.get("mae_kw", 20.5)),
        "rmse": float(m.get("rmse_kw", 34.0)),
        "mape": float(m.get("mape_pct", 7.5)),
        "r2": float(m.get("r2", 0.95)),
    }
    today = munich_today()
    tomorrow = today + pd.Timedelta(days=1)
    thresholds = get_decision_thresholds(str(tomorrow.date()))
    return SimpleNamespace(
        full_df=full_df, model=model, meta=meta,
        cap=meta["peak_power_kw"], dust_thr=dust_thr,
        backtest=backtest, daily_tbl=daily_tbl,
        thresholds=thresholds,
        today=today, tomorrow=tomorrow,
    )


def forecast_daily_row(X, pred, actual=None, with_rain=False):
    """One-row daily summary of a 24-hour day -> used for rule-based alerts."""
    d = pd.Timestamp(X.index[0]).normalize()
    clr = X["Clear Sky Irradiance"].sum() if "Clear Sky Irradiance" in X.columns else 0.0
    f_max = float(pred.max())
    a_max = float(actual.max()) if actual is not None else np.nan
    dev = (f_max - a_max) / a_max * 100.0 if (actual is not None and a_max > 0) else np.nan
    if "Cloud Cover" in X.columns:
        day_m = X["Clear Sky Irradiance"] > 20.0 if "Clear Sky Irradiance" in X.columns else (X["Irradiance"] > 0)
        c_day = X.loc[day_m, "Cloud Cover"] if day_m.any() else X["Cloud Cover"]
        c_swing = float(c_day.max() - c_day.min()) if len(c_day) else 0.0
    else:
        c_swing = np.nan
    return pd.DataFrame({
        "Forecast kW": [f_max],
        "Reference kW": [a_max],
        "Max Temp": [float(X["Temperature"].max())],
        "Mean Dust": [float(X["Dust"].mean()) if "Dust" in X.columns else 0.25],
        "Deviation %": [dev],
        "Clear-sky index": [float(X["Irradiance"].sum() / clr) if clr > 0 else 0.8],
        "Cloud Swing": [c_swing],
        **(rain_cols(d, X=X) if with_rain else {}),
    }, index=[d])


def fmt_acc(m):
    """Exact accuracy and error figures (shows N/A when no valid daylight/non-zero hours exist yet)."""
    def _f(v, suffix="", dec=2):
        return f"{v:.{dec}f}{suffix}" if (v is not None and pd.notna(v) and np.isfinite(v)) else "N/A"
    return {
        "accuracy": _f(m.get("accuracy"), " %", 2),
        "mae": _f(m.get("mae"), " kW", 2),
        "rmse": _f(m.get("rmse"), " kW", 2),
        "r2": _f(m.get("r2"), "", 4),
        "mape": _f(m.get("mape"), " %", 2),
    }


@st.cache_data(ttl=600, show_spinner=False)
def _sync_sequential_log_cached(today_str, cur_hour, src_tmw, maint_sig, _X_tmw):
    today = pd.Timestamp(today_str)
    tomorrow = today + pd.Timedelta(days=1)
    full_df = get_full_data()
    model, meta = get_model()
    pred_tmw = sc.predict(model, _X_tmw, meta["features"])
    pred_tmw = sc.apply_soiling_to_prediction(pred_tmw, tomorrow)
    sc.record_day_ahead_forecast(today, tomorrow, _X_tmw, pred_tmw, src_tmw, soiling_applied=True)
    clim = get_clear_sky_clim()
    d_cur = pd.Timestamp("2026-10-19")
    while d_cur <= today:
        sc.seed_past_sample(model, meta["features"], d_cur, clim=clim, forecast_only=(d_cur > today))
        d_cur += pd.Timedelta(days=1)
    return sc.sync_verification_log(today, clim=clim, full_df=full_df)


def ensure_sequential_log(ctx):
    """Ensures tomorrow's forecast is saved as pending, completed days (< today, e.g. Oct 19)
    have full 24h Forecast + Actual, today (e.g. Oct 20) has 24h Forecast + live Actual up to current hour,
    and tomorrow (e.g. Oct 21) has 24h Forecast only."""
    X_tmw, src_tmw, _ = tomorrow_weather(ctx)
    cur_hour = int(pd.Timestamp.now(tz=fw.TZ).hour)
    maint_sig = str(sc.load_maintenance())
    return _sync_sequential_log_cached(str(ctx.today.date()), cur_hour, src_tmw, maint_sig, X_tmw)


@st.cache_data(ttl=600, show_spinner=False)
def _build_sequential_log_df(today_str, log_sig, maint_sig, seq_more, n_dates, first_date, _verified, _ver_dates):
    today = pd.Timestamp(today_str)
    model, meta = get_model()
    cap = meta["peak_power_kw"]
    clim = get_clear_sky_clim()

    def _fnum(v, dec=2, na="N/A"):
        return f"{float(v):.{dec}f}" if (v is not None and pd.notna(v) and np.isfinite(v)) else na

    log_rows = []
    for t_str in _ver_dates:
        e = _verified[t_str]
        t_ts = pd.Timestamp(e["target_date"])
        p_s = pd.Series(np.asarray(e["forecast_kw"], dtype=float))
        if e.get("actual_kw") is not None:
            a_s = pd.Series(np.asarray([v if v is not None else np.nan for v in e["actual_kw"]], dtype=float))
            a_clean = a_s.dropna()
            wc_s = sc.compute_weather_corrected_forecast(model, meta["features"], e, clim, t_ts)
            wc_clean = wc_s.dropna() if wc_s is not None else pd.Series(dtype=float)
            em = sc.metrics(a_s, p_s, cap)
            last_h = int(e.get("last_actual_hour", 23))
            status_str = (
                f"Preliminary Verification (up to {last_h:02d}:00)"
                if t_ts == today
                else "Completed (Final Verification)"
            )
            if e.get("maintenance_info"):
                m_inf = e["maintenance_info"]
                m_lbl = sc.maint_type_label(m_inf)
                m_w = "24h" if m_inf.get("all_day", True) else sc.format_maint_window(m_inf)
                m_sym = "✔" if m_inf.get("completed", False) else "🛠"
                status_str += f" · {m_sym} {m_lbl} ({m_w})"
            row_item = {
                "Date": e["target_date"],
                "Forecast Issued": e["issued_date"],
                "Status": status_str,
                "Forecast Energy (kWh)": _fnum(p_s.sum(), 2),
                "Weather-Corrected (kWh)": _fnum(wc_clean.sum() if len(wc_clean) else np.nan, 2),
                "Simulated PV Energy (kWh)": _fnum(a_clean.sum() if len(a_clean) else np.nan, 2),
                "Forecast Peak (kW)": _fnum(p_s.max(), 2),
                "Simulated PV Peak (kW)": _fnum(a_clean.max() if len(a_clean) else np.nan, 2),
                "Accuracy (%)": _fnum(em["accuracy"], 2),
                "MAE (kW)": _fnum(em["mae"], 2),
                "RMSE (kW)": _fnum(em["rmse"], 2),
                "MAPE (%)": _fnum(em["mape"], 2),
                "R²": _fnum(em["r2"], 4),
            }
        else:
            st_f = "Verification Pending (Upcoming Day)"
            if e.get("maintenance_info"):
                m_inf = e["maintenance_info"]
                m_lbl = sc.maint_type_label(m_inf)
                m_w = "24h" if m_inf.get("all_day", True) else sc.format_maint_window(m_inf)
                m_sym = "✔" if m_inf.get("completed", False) else "🛠"
                st_f += f" · {m_sym} {m_lbl} ({m_w})"
            row_item = {
                "Date": e["target_date"],
                "Forecast Issued": e["issued_date"],
                "Status": st_f,
                "Forecast Energy (kWh)": _fnum(p_s.sum(), 2),
                "Weather-Corrected (kWh)": "Pending",
                "Simulated PV Energy (kWh)": "Pending",
                "Forecast Peak (kW)": _fnum(p_s.max(), 2),
                "Simulated PV Peak (kW)": "Pending",
                "Accuracy (%)": "N/A",
                "MAE (kW)": "N/A",
                "RMSE (kW)": "N/A",
                "MAPE (%)": "N/A",
                "R²": "N/A",
            }
        if seq_more:
            fc_cld = np.asarray(e.get("forecast_cloud") or [np.nan] * 24, dtype=float)
            fc_hum = np.asarray(e.get("forecast_humidity") or [np.nan] * 24, dtype=float)
            fc_wnd = np.asarray(e.get("forecast_wind") or [np.nan] * 24, dtype=float)
            fc_dst = np.asarray(e.get("forecast_dust") or [np.nan] * 24, dtype=float)
            fc_rnp = np.asarray(e.get("forecast_rain_prob") or [0.0] * 24, dtype=float)
            row_item["Forecast Cloud Cover (%)"] = _fnum(np.nanmean(fc_cld) if np.any(~np.isnan(fc_cld)) else np.nan, 1)
            row_item["Forecast Humidity (%)"] = _fnum(np.nanmean(fc_hum) if np.any(~np.isnan(fc_hum)) else np.nan, 1)
            row_item["Forecast Wind Speed (m/s)"] = _fnum(np.nanmean(fc_wnd) if np.any(~np.isnan(fc_wnd)) else np.nan, 2)
            row_item["Forecast Atmospheric Dust (AOD 550 nm)"] = _fnum(np.nanmean(fc_dst) if np.any(~np.isnan(fc_dst)) else np.nan, 2)
            row_item["Forecast Precipitation Probability (%)"] = _fnum(np.nanmax(fc_rnp) if np.any(~np.isnan(fc_rnp)) else 0.0, 0)
            if e.get("actual_kw") is not None:
                ac_cld = np.asarray([v if v is not None else np.nan for v in (e.get("actual_cloud") or [np.nan] * 24)], dtype=float)
                ac_hum = np.asarray([v if v is not None else np.nan for v in (e.get("actual_humidity") or [np.nan] * 24)], dtype=float)
                ac_wnd = np.asarray([v if v is not None else np.nan for v in (e.get("actual_wind") or [np.nan] * 24)], dtype=float)
                ac_dst = np.asarray([v if v is not None else np.nan for v in (e.get("actual_dust") or [np.nan] * 24)], dtype=float)
                ac_rnm = np.asarray([v if v is not None else np.nan for v in (e.get("actual_rain_mm") or [np.nan] * 24)], dtype=float)
                row_item["Observed Cloud Cover (%)"] = _fnum(np.nanmean(ac_cld) if np.any(~np.isnan(ac_cld)) else np.nan, 1)
                row_item["Observed Humidity (%)"] = _fnum(np.nanmean(ac_hum) if np.any(~np.isnan(ac_hum)) else np.nan, 1)
                row_item["Observed Wind Speed (m/s)"] = _fnum(np.nanmean(ac_wnd) if np.any(~np.isnan(ac_wnd)) else np.nan, 2)
                row_item["Observed Atmospheric Dust (AOD 550 nm)"] = _fnum(np.nanmean(ac_dst) if np.any(~np.isnan(ac_dst)) else np.nan, 2)
                row_item["Observed Precipitation (mm)"] = _fnum(np.nansum(ac_rnm) if np.any(~np.isnan(ac_rnm)) else np.nan, 2)
            else:
                row_item["Observed Cloud Cover (%)"] = "N/A"
                row_item["Observed Humidity (%)"] = "N/A"
                row_item["Observed Wind Speed (m/s)"] = "N/A"
                row_item["Observed Atmospheric Dust (AOD 550 nm)"] = "N/A"
                row_item["Observed Precipitation (mm)"] = "N/A"
        log_rows.append(row_item)
    return pd.DataFrame(log_rows)


# ------------------------------------------------------------------ UI helpers
def kpi(value, label, right="", right_color="#6B7C99", top=BLUE):
    st.markdown(
        f'<div class="kpi" style="border-top:4px solid {top}"><div class="v">{value}</div>'
        f'<div class="row"><span>{label}</span><b style="color:{right_color}">{right}</b></div></div>',
        unsafe_allow_html=True)


def state_card(main, detail, color, label="State"):
    """State KPI: condition (value), details on their own line, then the label — no overlap in narrow columns."""
    st.markdown(
        f'<div class="kpi" style="border-top:4px solid {color}"><div class="v" style="color:{color}" title="{main}">'
        f'{main}</div><div class="sub" style="color:{color}" title="{detail}">{detail}</div>'
        f'<div class="lbl">{label}</div></div>',
        unsafe_allow_html=True)


def header(title, subtitle_html=""):
    st.markdown(f'<div class="hdr"><span class="t">{title}</span><span class="s">{subtitle_html}</span></div>',
                unsafe_allow_html=True)


def verification_header(title, target_day, issued_day, scope_text, badge_text, badge_color):
    st.markdown(
        f'<div class="ver-hdr">'
        f'<div class="ver-hdr-top">'
        f'<span class="ver-hdr-title">{title}</span>'
        f'<span class="ver-hdr-badge" style="background:{badge_color}18;color:{badge_color};border:1px solid {badge_color}55;">'
        f'{badge_text}</span>'
        f'</div>'
        f'<div class="ver-hdr-meta">'
        f'<span class="item">Day: <b>{target_day:%Y-%m-%d}</b></span>'
        f'<span class="sep">·</span>'
        f'<span class="item">Forecast Issued: <b>{issued_day:%Y-%m-%d}</b></span>'
        f'<span class="sep">·</span>'
        f'<span class="item"><b>{scope_text}</b></span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def card_title(text):
    st.markdown(f'<div class="card-title">{text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=380):
    fig.update_layout(
        height=height, margin=dict(l=16, r=16, t=50, b=18), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13, color="#1C2F5E", family="Segoe UI, Arial, sans-serif"), hovermode="x unified",
        legend=dict(
            orientation="h",
            xref="container", x=0.0, xanchor="left",
            yref="container", y=0.985, yanchor="top",
            font=dict(size=11.5, color="#1C2F5E"),
            bgcolor="rgba(255,255,255,0.96)", bordercolor="#C9D8EE", borderwidth=1,
        ),
        modebar=dict(bgcolor="#FFFFFF", color="#1C2F5E", activecolor="#2B6CC4"),
    )
    fig.update_xaxes(
        gridcolor="#DCE6F5", linecolor="#1C2F5E", linewidth=1.4, showline=True,
        title_font=dict(size=14, color="#1C2F5E"),
        tickfont=dict(size=12.5, color="#1C2F5E"),
    )
    fig.update_yaxes(
        gridcolor="#DCE6F5", linecolor="#1C2F5E", linewidth=1.4, showline=True, rangemode="tozero",
        title_font=dict(size=14, color="#1C2F5E"),
        tickfont=dict(size=12.5, color="#1C2F5E"),
    )
    return fig


def show(fig):
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displaylogo": False,
            "displayModeBar": True,
            "modeBarButtonsToRemove": [
                "select2d", "lasso2d", "toggleSpikelines",
                "hoverClosestCartesian", "hoverCompareCartesian",
            ],
            "toImageButtonOptions": {"format": "png", "scale": 2},
        },
    )


def fmt_day(d):
    return f"{pd.Timestamp(d):%A %d %B %Y}"


# ------------------------------------------------------------------ Charts
FC_CHART_MODES = ["Bar", "Line", "Area"]
VER_CHART_MODES = ["Line", "Bar", "Step"]


def chart_selector(key, options):
    if hasattr(st, "segmented_control"):
        val = st.segmented_control("Chart Style", options, default=options[0], key=key, label_visibility="collapsed")
        return val if val in options else options[0]
    return st.radio("Chart Style", options, horizontal=True, key=key, label_visibility="collapsed")


def fig_hourly_compare(index, pred, actual, day, chart_type="Line", entry=None, weather_corrected=None):
    day = pd.Timestamp(day)
    fig = go.Figure()

    act_hover = "%{y:.2f} kW<extra>Simulated PV Production</extra>"
    fc_hover = "%{y:.2f} kW<extra>Day-Ahead Forecast</extra>"
    wc_hover = "%{y:.2f} kW<extra>Weather-Corrected Forecast</extra>"
    act_cd = None
    fc_cd = None

    if entry is not None:
        f_irr = entry.get("forecast_irr") or [0.0] * 24
        f_tmp = entry.get("forecast_temp") or [0.0] * 24
        a_irr = entry.get("actual_irr") or [None] * 24
        a_tmp = entry.get("actual_temp") or [None] * 24
        if actual is not None:
            act_cd = [
                f" (Obs. Irr: {float(ai):.0f} W/m² · Temp: {float(at):.1f}°C)"
                if ai is not None and pd.notna(ai) and at is not None and pd.notna(at) else ""
                for ai, at in zip(a_irr, a_tmp)
            ]
            act_hover = "<b>%{y:.2f} kW</b>%{customdata}<extra>Simulated PV Production</extra>"
        if pred is not None:
            a_vals = actual.values if actual is not None else [np.nan] * len(pred)
            fc_cd = [
                (f" (Diff: {float(p - a):+.2f} kW · Fcst Irr: {float(fi):.0f} W/m² · {float(ft):.1f}°C)"
                 if pd.notna(a) else f" (Fcst Irr: {float(fi):.0f} W/m² · {float(ft):.1f}°C)")
                for p, a, fi, ft in zip(pred.values, a_vals, f_irr, f_tmp)
            ]
            fc_hover = "<b>%{y:.2f} kW</b>%{customdata}<extra>Day-Ahead Forecast</extra>"

    has_wc = weather_corrected is not None and weather_corrected.notna().any()

    if chart_type == "Bar":
        if actual is not None:
            fig.add_trace(go.Bar(x=index, y=actual.values, name="Simulated PV Production", marker_color=BLUE,
                                 customdata=act_cd, hovertemplate=act_hover))
        if has_wc:
            fig.add_trace(go.Bar(x=index, y=weather_corrected.values, name="Weather-Corrected Forecast", marker_color=GREEN, opacity=0.85,
                                 hovertemplate=wc_hover))
        if pred is not None:
            fig.add_trace(go.Bar(x=index, y=pred.values, name="Day-Ahead Forecast", marker_color=RED, opacity=0.9,
                                 customdata=fc_cd, hovertemplate=fc_hover))
        fig.update_layout(barmode="group")
    elif chart_type == "Step":
        if actual is not None:
            fig.add_trace(go.Scatter(x=index, y=actual.values, name="Simulated PV Production", mode="lines+markers",
                                     line=dict(color=BLUE, width=3, shape="hv"), marker=dict(size=6),
                                     fill="tozeroy", fillcolor="rgba(43,108,196,0.12)",
                                     customdata=act_cd, hovertemplate=act_hover))
        if has_wc:
            fig.add_trace(go.Scatter(x=index, y=weather_corrected.values, name="Weather-Corrected Forecast", mode="lines",
                                     line=dict(color=GREEN, width=2.5, dash="dashdot", shape="hv"),
                                     hovertemplate=wc_hover))
        if pred is not None:
            fill_mode = "tozeroy" if actual is None else None
            fill_col = "rgba(192,57,43,0.12)" if actual is None else None
            fig.add_trace(go.Scatter(x=index, y=pred.values, name="Day-Ahead Forecast", mode="lines+markers",
                                     line=dict(color=RED, width=3, dash="dash", shape="hv"),
                                     marker=dict(size=6, symbol="diamond"),
                                     fill=fill_mode, fillcolor=fill_col,
                                     customdata=fc_cd, hovertemplate=fc_hover))
    else:
        if actual is not None:
            fig.add_trace(go.Scatter(x=index, y=actual.values, name="Simulated PV Production", mode="lines+markers",
                                     line=dict(color=BLUE, width=3), marker=dict(size=6), fill="tozeroy",
                                     fillcolor="rgba(43,108,196,0.15)",
                                     customdata=act_cd, hovertemplate=act_hover))
        if has_wc:
            fig.add_trace(go.Scatter(x=index, y=weather_corrected.values, name="Weather-Corrected Forecast", mode="lines",
                                     line=dict(color=GREEN, width=2.5, dash="dashdot"),
                                     hovertemplate=wc_hover))
        if pred is not None:
            fill_mode = "tozeroy" if actual is None else None
            fill_col = "rgba(192,57,43,0.12)" if actual is None else None
            fig.add_trace(go.Scatter(x=index, y=pred.values, name="Day-Ahead Forecast", mode="lines+markers",
                                     line=dict(color=RED, width=3, dash="dash"), marker=dict(size=6, symbol="diamond"),
                                     fill=fill_mode, fillcolor=fill_col,
                                     customdata=fc_cd, hovertemplate=fc_hover))

    if entry is not None and actual is not None and entry.get("last_actual_hour") is not None:
        lh = int(entry["last_actual_hour"])
        if 0 <= lh < 23:
            ts_now = day + pd.Timedelta(hours=lh)
            fig.add_vline(x=ts_now, line_width=1.8, line_dash="dot", line_color=ORANGE)
            fig.add_annotation(
                x=ts_now, y=1.0, yref="paper",
                text=f"Preliminary ({lh:02d}:00)", showarrow=False,
                font=dict(size=11, color=ORANGE),
                bgcolor="rgba(255,255,255,0.92)", bordercolor=ORANGE, borderwidth=1, borderpad=3,
                yshift=4,
            )

    fig.update_xaxes(tickformat="%H:%M", dtick=3 * 3600 * 1000, range=[day - pd.Timedelta(minutes=30),
                     day + pd.Timedelta(hours=23, minutes=30)],
                     title=f"Hour of day — {fmt_day(day)} (Munich time, Europe/Berlin)")
    fig.update_yaxes(title="Power (kW)")
    return style_fig(fig)


def fig_forecast_module(Xday, pred, clear, actual, day, chart_type="Bar", height=420):
    labels = [f"{h:02d}:00" for h in Xday.index.hour]
    irr_v = Xday["Irradiance"].values if "Irradiance" in Xday.columns else np.zeros(len(Xday))
    tmp_v = Xday["Temperature"].values if "Temperature" in Xday.columns else np.zeros(len(Xday))
    cld_v = Xday["Cloud Cover"].values if "Cloud Cover" in Xday.columns else np.zeros(len(Xday))
    cdata = np.column_stack([irr_v, tmp_v, cld_v])
    fc_hover = (
        "<b>%{y:.1f} kW</b> &nbsp;<span style='color:#44556F'>"
        "(Irr: %{customdata[0]:.0f} W/m² · Temp: %{customdata[1]:.1f}°C · Cloud: %{customdata[2]:.0f}%)</span>"
        "<extra>Day-Ahead Forecast</extra>"
    )
    fig = go.Figure()
    if chart_type == "Line":
        fig.add_trace(go.Scatter(x=labels, y=pred.values, name="Day-Ahead Forecast", mode="lines+markers",
                                 line=dict(color=RED, width=3), marker=dict(size=6),
                                 customdata=cdata, hovertemplate=fc_hover))
    elif chart_type == "Area":
        fig.add_trace(go.Scatter(x=labels, y=pred.values, name="Day-Ahead Forecast", mode="lines+markers",
                                 line=dict(color=RED, width=3, shape="spline"), marker=dict(size=6),
                                 fill="tozeroy", fillcolor="rgba(192,57,43,0.15)",
                                 customdata=cdata, hovertemplate=fc_hover))
    else:
        fig.add_trace(go.Bar(x=labels, y=pred.values, name="Day-Ahead Forecast", marker_color=RED, opacity=0.9,
                             customdata=cdata, hovertemplate=fc_hover))
    if clear is not None:
        fig.add_trace(go.Scatter(
            x=labels, y=clear.values, name="Clear-Sky Potential", mode="lines",
            line=dict(color=GREEN, width=2.2, dash="dot"),
            visible="legendonly",
            hovertemplate="<b>%{y:.1f} kW</b> (Clear-Sky Max)<extra>Clear-Sky Potential</extra>",
        ))
    if actual is not None:
        fig.add_trace(go.Scatter(x=labels, y=actual.values, name="Simulated PV Production", mode="lines+markers",
                                 line=dict(color=BLUE, width=2.5, dash="dot"), marker=dict(size=6),
                                 hovertemplate="%{y:.1f} kW<extra>Simulated PV Production</extra>"))
    fig.update_xaxes(title=f"Hour of day — {fmt_day(day)} (Munich time, Europe/Berlin)", tickangle=-45, type="category")
    fig.update_yaxes(title="Power (kW)")
    return style_fig(fig, height=height)


# ------------------------------------------------------------------ Pages
def page_login():
    left, right = st.columns([1, 1.1], gap="medium")
    rays = "".join(
        f'<line x1="{50 + 31 * math.cos(a):.1f}" y1="{50 + 31 * math.sin(a):.1f}" '
        f'x2="{50 + 42 * math.cos(a):.1f}" y2="{50 + 42 * math.sin(a):.1f}" stroke="#C9700F" stroke-width="6" '
        f'stroke-linecap="round"/>' for a in [i * math.pi / 4 for i in range(8)])
    with left:
        with st.container(key="login_brand"):
            st.markdown(
                f'<svg width="120" height="120" viewBox="0 0 100 100"><circle cx="50" cy="50" r="17" fill="none" '
                f'stroke="#C9700F" stroke-width="7"/>{rays}</svg>'
                f'<div style="color:white;font-size:2.1rem;font-weight:700;margin-top:1rem">SolarForecast</div>'
                f'<div style="color:#8FA6CF;font-size:1.05rem;margin-top:2.2rem;line-height:1.6">'
                f'AI-Powered Energy Intelligence<br>Munich Solar Station (Germany)</div>'
                f'<div style="width:260px;height:7px;background:{BLUE};margin-top:2rem"></div>',
                unsafe_allow_html=True)
    with right:
        with st.container(key="login_form"):
            st.markdown(f'<div style="font-size:2rem;font-weight:700;color:{NAVY};margin-top:.5rem">Welcome back</div>'
                        f'<div style="color:#6B7C99;margin:.6rem 0 1.6rem 0">Sign in to your account to continue</div>',
                        unsafe_allow_html=True)
            with st.form("login"):
                email = st.text_input("Username", placeholder="admin")
                pw = st.text_input("Password", type="password", placeholder="Password")
                ok = st.form_submit_button("→  SIGN IN", type="primary", width="stretch")
            if ok:
                if check_login(email, pw):
                    st.session_state["auth"] = True
                    st.rerun()
                else:
                    st.error("Invalid username or password.")


def forecast_kpis(pred, X):
    win = sc.peak_window(pred)
    return {"Peak Production Period": f"{win[0]:02d}:00–{win[1]:02d}:00" if win else "—",
            "Peak Power": f"{pred.max():,.2f} kW",
            "Daily Energy": f"{pred.sum():,.2f} kWh"}


def page_dashboard(ctx):
    day = ctx.tomorrow
    with st.container(key="card_head"):
        header("Main Dashboard — Tomorrow's Forecast (Day-Ahead)",
               f"{sc.STATION['name']} &nbsp;·&nbsp; {fmt_day(day)}")

    X, src, live = tomorrow_weather(ctx)
    feats = ctx.meta["features"]
    pred = sc.predict(ctx.model, X, feats)
    pred = sc.apply_soiling_to_prediction(pred, day)
    sc.record_day_ahead_forecast(ctx.today, day, X, pred, src, soiling_applied=True)
    pred = sc.apply_maintenance_to_prediction(pred, day)
    clear = sc.predict(ctx.model, sc.clear_sky_inputs(X), feats)
    k = forecast_kpis(pred, X)
    tmw_row = forecast_daily_row(X, pred, with_rain=True)
    day_alerts = sc.build_alerts(tmw_row, ctx.dust_thr)
    maint_sched = sc.load_maintenance()
    today_str = ctx.today.strftime("%Y-%m-%d")
    if today_str in maint_sched and not maint_sched[today_str].get("completed", False):
        m_td = maint_sched[today_str]
        m_lbl = sc.maint_type_label(m_td)
        note_td = m_td.get("note", f"Scheduled {m_lbl.lower()}")
        all_td = m_td.get("all_day", True)
        win_td = "Full Day (24h · 00:00–23:59)" if all_td else f"Window {sc.format_maint_window(m_td)}"
        td_row = pd.DataFrame([{
            "Date": ctx.today,
            "Type": f"Scheduled {m_lbl} (Today {today_str} · {win_td})",
            "Severity": "Warning",
            "Details": f"{note_td} · Active today ({today_str}, {win_td}). Recommended action: Adjust expected available output.",
        }])
        day_alerts = pd.concat([td_row, day_alerts], ignore_index=True)

    m_tmw = maint_sched.get(pd.Timestamp(day).strftime("%Y-%m-%d"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(k["Peak Power"], "Forecast Peak", k["Peak Production Period"], "#44556F", BLUE)
    with c2:
        kpi(k["Daily Energy"], "Forecast Energy", "Tomorrow (Day-Ahead)", "#6B7C99", BLUE)
    with c3:
        op = sc.operational_decision(pred.sum(), ctx.thresholds, maint_info=m_tmw)
        state_card(op["badge"], op["action"], op["color"], "Operational Decision")
    with c4:
        kpi(f"{len(day_alerts)}", "Alerts Tomorrow", day_alerts["Type"].iloc[0] if len(day_alerts) else "None",
            ORANGE if len(day_alerts) else GREEN, ORANGE)

    left, right = st.columns([2.1, 1])
    with left:
        with st.container(key="card_chart"):
            ch_t1, ch_t2 = st.columns([2.1, 1.3], vertical_alignment="center")
            with ch_t1:
                card_title("Tomorrow's Forecast (Day-Ahead)")
            with ch_t2:
                dash_chart = chart_selector("dash_chart_mode", FC_CHART_MODES)
            show(fig_forecast_module(X, pred, clear, None, day, chart_type=dash_chart, height=520))
    with right:
        with st.container(key="card_alerts"):
            card_title("Alerts for Tomorrow")
            if len(day_alerts) == 0:
                st.markdown(f'<div class="alert-item"><span class="ic" style="color:{GREEN}">✔</span>'
                            f'<span class="tx">No weather or maintenance alerts expected tomorrow.</span></div>', unsafe_allow_html=True)
            for _, a in day_alerts.iterrows():
                color = ORANGE if a["Severity"] == "Warning" else BLUE
                icon = "⚠" if a["Severity"] == "Warning" else "ℹ"
                st.markdown(f'<div class="alert-item"><span class="ic" style="color:{color}">{icon}</span>'
                            f'<span class="tx"><span class="tt" style="color:{color}">{a["Type"]}</span><br>'
                            f'{a["Details"]}</span></div>', unsafe_allow_html=True)
            wcol = GREEN if live else ORANGE
            st.markdown(f'<div class="alert-item"><span class="ic" style="color:{wcol}">{"✔" if live else "⚠"}</span>'
                        f'<span class="tx"><span class="tt" style="color:{wcol}">Weather input</span><br>'
                        f'{src}</span></div>', unsafe_allow_html=True)


# ---------------- Forecast page state helpers (callbacks run before the widgets are re-created)
FC_KEYS = list(sc.PARAM_SPECS)


def _fc_set_widgets(vals):
    for k in FC_KEYS:
        st.session_state[f"fc_in_{k}"] = None if vals is None else float(vals[k])


def _fc_accept(inputs, issues, warnings):
    st.session_state["fc_result"] = {"inputs": inputs, "issues": issues, "warnings": warnings,
                                     "state": sc.forecast_state(issues, warnings)}
    st.session_state.pop("fc_rejected", None)


def cb_fetch_weather(ctx, ranges, force=True):
    X, src, live = tomorrow_weather(ctx, force=force)
    st.session_state["fc_base"] = (X, src)
    vals = sc.day_params(X)
    _fc_set_widgets(vals)
    issues, warnings = sc.validate_inputs(vals, ranges, X["Clear Sky Irradiance"].max())
    _fc_accept(vals, issues, warnings)
    st.session_state["fc_msg"] = (("success", "Inputs filled from tomorrow's weather forecast for Munich.") if live else
                                  ("warning", "Weather service unreachable — typical seasonal values were used instead."))


def cb_clear():
    _fc_set_widgets(None)
    for k in ("fc_result", "fc_rejected"):
        st.session_state.pop(k, None)
    st.session_state["fc_msg"] = ("info", "All values cleared. Enter new values, or press Fetch.")


def render_openmeteo_notes():
    """Collapsible Open-Meteo calculation notes with interactive web UI charts and live JSON links."""
    city_name = sc.STATION["name"]
    tz_enc = fw.TZ.replace("/", "%2F")
    w_ui_url = (
        f"https://open-meteo.com/en/docs#latitude={fw.LAT}&longitude={fw.LON}"
        f"&hourly={fw.WEATHER_VARS},{fw.RAIN_VARS}&timezone={tz_enc}&wind_speed_unit=ms&forecast_days=3"
    )
    aq_ui_url = (
        f"https://open-meteo.com/en/docs/air-quality-api#latitude={fw.LAT}&longitude={fw.LON}"
        f"&hourly=aerosol_optical_depth&timezone={tz_enc}&forecast_days=3"
    )
    w_json_url = fw._query(fw.FC_URL, f"&hourly={fw.WEATHER_VARS},{fw.RAIN_VARS}&forecast_days=3&wind_speed_unit=ms")
    aq_json_url = fw._query(fw.AQ_URL, "&hourly=aerosol_optical_depth&forecast_days=3")
    with st.expander("Open-Meteo calculation notes & live data links", expanded=False):
        st.markdown(
            f"**Open-Meteo live verification ({city_name} · {fw.LAT}°N, {fw.LON}°E · `{fw.TZ}`):**\n"
            f"- **Weather Forecast**: [Interactive Charts UI]({w_ui_url}) &nbsp;·&nbsp; [Raw API JSON]({w_json_url})\n"
            f"- **Air Quality (CAMS AOD)**: [Interactive Charts UI]({aq_ui_url}) &nbsp;·&nbsp; [Raw API JSON]({aq_json_url})\n\n"
            "**How hourly Open-Meteo values are aggregated & aligned to NASA POWER conventions:**\n"
            "- **Solar Irradiance (W/m²)**: Daily peak of hourly `shortwave_radiation` aligned to `[H, H+1)`.\n"
            "- **Temperature (°C)**: Daily max of hourly 2 m temperature (`temperature_2m`, midpoint mean over `[H, H+1)`).\n"
            "- **Cloud Cover & Humidity (%)**: 24-hour daily mean of hourly values.\n"
            "- **Wind Speed at 2 m (m/s)**: 24-hour daily mean scaled from Open-Meteo `wind_speed_10m` via Hellmann power law `(2/10)^0.143` to match NASA POWER `WS2M`.\n"
            "- **Atmospheric AOD (550 nm)**: 24-hour daily mean from Open-Meteo Air Quality API (CAMS); airborne aerosol proxy, not direct panel dust.\n"
            "- **Precipitation Probability (%)**: Daily maximum hourly `precipitation_probability`."
        )


def page_forecast(ctx):
    day = ctx.tomorrow
    with st.container(key="card_head"):
        header("Forecast Module — Tomorrow's Forecast (Day-Ahead)",
               f"{sc.STATION['name']} &nbsp;·&nbsp; {fmt_day(day)}")

    ranges = get_seasonal_ranges(str(day.date()))
    if st.session_state.get("fc_day") != day:
        st.session_state["fc_day"] = day
        cb_fetch_weather(ctx, ranges, force=False)
        st.session_state.pop("fc_msg", None)
    base_X, base_src = st.session_state["fc_base"]
    if any(f"fc_in_{k}" not in st.session_state for k in FC_KEYS):
        prev = st.session_state.get("fc_result")
        _fc_set_widgets(prev["inputs"] if prev else None)
    cs_peak = float(base_X["Clear Sky Irradiance"].max())
    reject = None

    left, right = st.columns([1, 2.35])
    with left:
        with st.container(key="card_inputs"):
            card_title("Input Parameters")
            with st.form("form_fc"):
                vals = {}
                for k, (label, dec, lo_, hi_) in sc.PARAM_SPECS.items():
                    r = ranges[k]
                    vals[k] = st.number_input(
                        label, min_value=lo_, max_value=hi_,
                        step=10.0 ** -dec if dec else 1.0, format=f"%.{dec}f",
                        key=f"fc_in_{k}",
                        placeholder=f"typical {r['typ_lo']} – {r['typ_hi']} (climate {r.get('clim_lo', r['lo'])}–{r.get('clim_hi', r['hi'])})",
                    )
                run = st.form_submit_button("RUN FORECAST", type="primary", width="stretch")
            b1, b2 = st.columns(2)
            b1.button("Fetch", icon=":material/cloud_download:", width="stretch",
                      key="btn_fetch", on_click=cb_fetch_weather, args=(ctx, ranges))
            b2.button("Clear", icon=":material/restart_alt:", width="stretch", key="btn_clear",
                      on_click=cb_clear)
            if "fc_msg" in st.session_state:
                kind, msg = st.session_state.pop("fc_msg")
                getattr(st, kind)(msg)
            render_openmeteo_notes()

    if run:
        if any(v is None for v in vals.values()):
            reject = ("Please fill in all seven values (or fetch the weather forecast) before running the forecast.", [])
        else:
            vals = {k: round(float(v), sc.PARAM_SPECS[k][1]) for k, v in vals.items()}
            issues, warnings = sc.validate_inputs(vals, ranges, cs_peak)
            sig = tuple(vals.values())
            if issues and st.session_state.get("fc_rejected") != sig:
                st.session_state["fc_rejected"] = sig
                reject = ("Cannot forecast: the entered data are physically impossible on Earth's surface.", issues)
            else:
                _fc_accept(vals, issues, warnings)

    res = st.session_state.get("fc_result")
    with right:
        with st.container(key="card_results"):
            if reject:
                card_title(f"Forecast Results — {fmt_day(day)}")
                st.error(f"**{reject[0]}**" + "".join(f"\n- {i}" for i in reject[1]))
                if reject[1]:
                    st.info("Correct the values within scientific bounds, fetch tomorrow's weather forecast, "
                            "or press **RUN FORECAST** again with the same values to force a forecast.")
                return
            if res is None:
                card_title(f"Forecast Results — {fmt_day(day)}")
                st.info("No forecast yet. Enter the input values and press RUN FORECAST, "
                        "or use “Fetch tomorrow's weather — Munich”.")
                return
            render_forecast_results(ctx, day, base_X, base_src, res)


def scenario_forecast(ctx, base_X, res):
    """Hourly inputs, forecast, and clear-sky potential for an accepted forecast request."""
    inputs = res["inputs"]
    modified = sc.scenario_is_modified(inputs, sc.day_params(base_X))
    Xs = sc.apply_scenario(base_X, inputs) if modified else base_X
    feats = ctx.meta["features"]
    pred_raw = sc.predict(ctx.model, Xs, feats)
    pred_raw = sc.apply_soiling_to_prediction(pred_raw, ctx.tomorrow, rain_prob=inputs.get("rain_prob"))
    pred = sc.apply_maintenance_to_prediction(pred_raw, ctx.tomorrow)
    clear = sc.predict(ctx.model, sc.clear_sky_inputs(Xs), feats)
    return Xs, pred, pred_raw, clear, modified


def render_forecast_results(ctx, day, base_X, base_src, res):
    state = res["state"]
    Xs, pred, pred_raw, clear, modified = scenario_forecast(ctx, base_X, res)
    if not modified:
        sc.record_day_ahead_forecast(ctx.today, day, Xs, pred_raw, base_src, soiling_applied=True)
    main_cond, sub_cond, cond_color_key = sc.describe_day_state(
        Xs, pred, res["inputs"], res["issues"], res.get("warnings")
    )
    scol = STATE_COLORS[cond_color_key]

    kpis = forecast_kpis(pred, Xs)
    kpis["State"] = main_cond
    note = (f"State: {main_cond} ({sub_cond}) · Inputs: " +
            ", ".join(f"{sc.PARAM_SPECS[k][0].split(' (')[0]} = {v}" for k, v in res["inputs"].items()))
    r1, r2, r3 = st.columns([2.5, 0.9, 1], vertical_alignment="center")
    with r1:
        card_title(f"Forecast Results — {fmt_day(day)}")
    with r2:
        fc_chart = chart_selector("fc_chart_mode", FC_CHART_MODES)
    with r3:
        st.download_button(
            "Export PDF",
            data=lambda: sc.make_pdf(day, kpis, Xs, pred, clear, None, note),
            file_name=f"solar_forecast_{day:%Y-%m-%d}.pdf",
            mime="application/pdf", width="stretch", type="primary", key="pdf_fc",
        )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(kpis["Peak Production Period"], "Peak Production Period", top=BLUE)
    with c2:
        kpi(kpis["Peak Power"], "Peak Power", top=BLUE)
    with c3:
        kpi(kpis["Daily Energy"], "Daily Energy", top=BLUE)
    with c4:
        state_card(main_cond, sub_cond, scol)

    show(fig_forecast_module(Xs, pred, None, None, day, chart_type=fc_chart))
    if state == sc.STATE_BAD:
        st.error("**Forced forecast (outside physical Earth bounds):**" + "".join(f"\n- {i}" for i in res["issues"]))
    cs_peak = float(base_X["Clear Sky Irradiance"].max())
    var_cloud = sc.variable_cloud_advisory(res["inputs"], cs_peak)
    if var_cloud:
        st.warning(f"**{var_cloud['title']}**\n\n{var_cloud['message']}")
    if res.get("warnings"):
        st.info(
            "**Weather & Scenario Advisories:**"
            + "".join(f"\n- {w}" for w in res["warnings"])
        )


def _fmt_series_display(vals, dec=2, na_label="N/A"):
    out = []
    for v in vals:
        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)) or pd.isna(v):
            out.append(na_label)
        else:
            out.append(f"{float(v):.{dec}f}")
    return out


def page_verification(ctx):
    verified, _ = ensure_sequential_log(ctx)

    if not verified:
        with st.container(key="card_head"):
            header("24-Hour Forecast Verification — Sequential Log",
                   f"{sc.STATION['name']} &nbsp;·&nbsp; Up to Tomorrow ({ctx.tomorrow:%Y-%m-%d})")
        with st.container(key="card_empty_ver"):
            card_title("Sequential Forecast Log")
            st.info(f"No verified records up to ({ctx.today:%Y-%m-%d}) yet.")
        return

    ver_dates = sorted(verified.keys())
    min_d = pd.Timestamp(ver_dates[0]).date()
    max_d = pd.Timestamp(ver_dates[-1]).date()
    default_d = min(max(ctx.today.date(), min_d), max_d)

    day_col, date_col = st.columns([3.6, 1])
    with date_col:
        with st.container(key="card_ver_date", height="stretch"):
            picked = st.date_input(
                "Verification Date",
                value=default_d, min_value=min_d, max_value=max_d, format="YYYY-MM-DD",
                key="ver_seq_date",
            )
    sel_key = pd.Timestamp(picked).strftime("%Y-%m-%d")
    if sel_key not in verified:
        sel_key = ver_dates[-1]
    entry = verified[sel_key]
    target_day = pd.Timestamp(entry["target_date"])
    issued_day = pd.Timestamp(entry["issued_date"])
    has_actual = entry.get("actual_kw") is not None
    is_today_live = has_actual and (target_day == ctx.today)
    last_hr = int(entry.get("last_actual_hour", 23)) if has_actual else None

    with day_col:
        with st.container(key="card_ver_head", height="stretch"):
            if is_today_live:
                verification_header(
                    "Preliminary Verification (In-Progress Day)",
                    target_day, issued_day,
                    f"24h Forecast · Simulated PV up to {last_hr:02d}:00",
                    f"In-Progress · Up to {last_hr:02d}:00",
                    BLUE,
                )
            elif has_actual:
                verification_header(
                    "Final Verification (Completed Day)",
                    target_day, issued_day,
                    "24h Forecast vs Simulated PV Production",
                    "Completed · 24h Verified",
                    GREEN,
                )
            else:
                verification_header(
                    "Forecast Verification — Verification Pending",
                    target_day, issued_day,
                    "Forecast Only · Simulated PV Production Pending",
                    "Upcoming · Pending",
                    ORANGE,
                )

    idx = pd.date_range(target_day, periods=24, freq="h", name="Datetime")
    pred = pd.Series(np.asarray(entry["forecast_kw"], dtype=float), index=idx)
    f_peak = float(pred.max())
    f_kwh = float(pred.sum())
    clim = get_clear_sky_clim()
    ver_m = None
    ver_calc = None

    if has_actual:
        actual = pd.Series(np.asarray([v if v is not None else np.nan for v in entry["actual_kw"]], dtype=float), index=idx)
        wc_pred = sc.compute_weather_corrected_forecast(ctx.model, ctx.meta["features"], entry, clim, target_day)
        a_valid = actual.dropna()
        a_peak = float(a_valid.max()) if len(a_valid) else float("nan")
        a_kwh = float(a_valid.sum()) if len(a_valid) else float("nan")
        wc_valid = wc_pred.dropna() if wc_pred is not None else pd.Series(dtype=float)
        wc_kwh = float(wc_valid.sum()) if len(wc_valid) else float("nan")
        m = sc.metrics(actual, pred, ctx.cap)
        ver_m = m
        valid_pair = actual.notna() & pred.notna()
        a_p = actual[valid_pair]
        f_p = pred[valid_pair]
        dl_mask = (a_p > 0.0) | (f_p > 0.0)
        if dl_mask.any():
            a_dl = a_p[dl_mask]
            f_dl = f_p[dl_mask]
            err_dl = a_dl - f_dl
            abs_sum = float(err_dl.abs().sum())
            ss_res = float((err_dl ** 2).sum())
            ss_tot = float(((a_dl - a_dl.mean()) ** 2).sum())
            ver_calc = {
                "date": target_day.strftime("%Y-%m-%d"),
                "n_daylight": int(len(a_dl)),
                "sum_fc": float(f_dl.sum()),
                "sum_sim": float(a_dl.sum()),
                "denom": max(float(a_dl.sum()), float(f_dl.sum())),
                "abs_err_sum": abs_sum,
                "ss_res": ss_res,
                "ss_tot": ss_tot,
                "wc_kwh": wc_kwh,
                "fc_comp_kwh": float(pred[actual.notna()].sum()) if is_today_live else f_kwh,
                "sim_kwh": a_kwh,
                "m": m,
                "m_fmt": fmt_acc(m),
            }
        m_fmt = fmt_acc(m)
        peak_diff = (f_peak - a_peak) if pd.notna(a_peak) else float("nan")
        f_comp_kwh = float(pred[actual.notna()].sum()) if is_today_live else f_kwh
        energy_diff = (f_comp_kwh - a_kwh) if pd.notna(a_kwh) else float("nan")
        resid_diff = (wc_kwh - a_kwh) if (pd.notna(wc_kwh) and pd.notna(a_kwh)) else float("nan")

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi(m_fmt["accuracy"],
                f"Preliminary Accuracy (to {last_hr:02d}:00)" if is_today_live else "24-Hour Accuracy",
                f"MAPE {m_fmt['mape']} ({m['mape_valid_hours']} valid hrs)", "#44556F", GREEN)
        with c2:
            kpi(f"{f_kwh:,.2f} kWh",
                "Day-Ahead Forecast Energy (Full 24h)" if is_today_live else "Day-Ahead Forecast Energy",
                (f"{energy_diff:+,.2f} kWh vs Sim. PV" + (f" (to {last_hr:02d}:00)" if is_today_live else "")) if pd.notna(energy_diff) else "N/A",
                GREEN if (pd.notna(energy_diff) and abs(energy_diff) < 350) else ORANGE, BLUE)
        with c3:
            kpi(f"{wc_kwh:,.2f} kWh" if pd.notna(wc_kwh) else "N/A",
                "Weather-Corrected Forecast" + (f" (to {last_hr:02d}:00)" if is_today_live else ""),
                f"Residual: {resid_diff:+,.2f} kWh" if pd.notna(resid_diff) else "N/A",
                GREEN if (pd.notna(resid_diff) and abs(resid_diff) < 250) else ORANGE, GREEN)
        with c4:
            kpi(m_fmt["mae"],
                f"Preliminary MAE (to {last_hr:02d}:00)" if is_today_live else "24-Hour MAE",
                f"RMSE {m_fmt['rmse']} · R² {m_fmt['r2']}", "#6B7C99", BLUE)
        with c5:
            kpi(f"{a_kwh:,.2f} kWh" if pd.notna(a_kwh) else "N/A",
                f"Simulated PV Energy (to {last_hr:02d}:00)" if is_today_live else "Simulated PV Production (24h)",
                f"Peak {a_peak:,.2f} kW (Simulated)" if pd.notna(a_peak) else "N/A", "#6B7C99", "#44556F")

        diag = sc.diagnose_deviation(
            actual.values, pred.values,
            entry["actual_irr"], entry["forecast_irr"],
            sc.DEVIATION_ALERT_PCT,
            target_date=target_day,
            entry=entry,
            dust_thr=ctx.dust_thr,
            weather_corrected_kw=wc_pred.values if wc_pred is not None else None,
            is_preliminary=is_today_live,
        )
        w_note = diag.get("weather_note", "")
        w_note_html = (
            f'<div style="width:100%;box-sizing:border-box;font-size:.86rem;color:#2B3A55;background:#F2F6FC;'
            f'border:1px solid #D7E3F4;border-radius:4px;padding:.32rem .75rem;margin-top:.5rem;">'
            f'<b style="color:#1C2F5E;">Observed Weather Impact:</b> &nbsp;{w_note}</div>'
            if w_note else ""
        )
        diag_header = (
            "Preliminary Verification & Diagnostics (In-Progress Day) — Weather Error vs. PV Performance"
            if is_today_live
            else "Post-Day Verification & Diagnostics — Weather Error vs. PV Performance"
        )
        with st.container(key="card_diag"):
            st.markdown(
                f'<div style="border-left:4px solid {diag["color"]};padding:.25rem 0 .25rem .85rem;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.8rem 1.2rem;">'
                f'<div style="flex:1;min-width:320px;">'
                f'<div style="font-size:.84rem;font-weight:700;color:#6B7C99;text-transform:uppercase;letter-spacing:.05em;margin-bottom:.45rem;">'
                f'{diag_header}</div>'
                f'<div style="font-size:1.16rem;font-weight:700;color:{diag["color"]};line-height:1.35;margin-bottom:.4rem;">'
                f'{diag["icon"]} &nbsp;{diag["status"]} &nbsp;·&nbsp; '
                f'<span style="font-size:.95rem;color:#2B3A55;font-weight:600;">{diag["diagnosis"]}</span></div>'
                f'<div style="font-size:.90rem;color:#44556F;line-height:1.55;">{diag["cause"]} '
                f'<span style="color:#6B7C99;">(Total Dev: <b style="color:#2B3A55;">{diag["power_dev_pct"]:.2f}%</b> · '
                f'Weather Error: <b style="color:#2B3A55;">{diag["weather_err_pct"]:.2f}%</b> · '
                f'Residual Dev: <b style="color:#2B3A55;">{diag.get("residual_dev_pct", 0.0):.2f}%</b>)</span></div>'
                f'</div>'
                f'<div style="text-align:right;flex-shrink:0;">'
                f'<span class="badge" style="background:{diag["color"]}18;color:{diag["color"]};border:1.5px solid {diag["color"]};'
                f'padding:7px 16px;font-size:.86rem;font-weight:700;border-radius:14px;white-space:nowrap;display:inline-block;">'
                f'{diag["action"]}</span>'
                f'</div>'
                f'</div>'
                f'{w_note_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        resid = pred - actual
        with st.container(key="card_hourly"):
            v_ch1, v_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with v_ch1:
                if is_today_live:
                    card_title(f"24-Hour Hourly Profile — Preliminary Verification up to {last_hr:02d}:00 ({fmt_day(target_day)})")
                else:
                    card_title(f"24-Hour Hourly Profile — Forecast vs Weather-Corrected vs Simulated PV ({fmt_day(target_day)})")
            with v_ch2:
                ver_chart = chart_selector("ver_chart_mode", VER_CHART_MODES)
            show(fig_hourly_compare(idx, pred, actual, target_day, chart_type=ver_chart, entry=entry, weather_corrected=wc_pred))

        with st.container(key="card_table"):
            t_ch1, t_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with t_ch1:
                if is_today_live:
                    card_title(f"Hourly Comparison Table — {fmt_day(target_day)} (Preliminary Verification · Future hours shown as N/A)")
                else:
                    card_title(f"Hourly Comparison Table — {fmt_day(target_day)} (Forecast vs Weather-Corrected vs Simulated PV)")
            with t_ch2:
                more_details = st.toggle("More details", value=False, key="ver_more_details")

            def _opt_arr(key):
                raw = entry.get(key)
                if raw is None:
                    return [np.nan] * 24
                return [float(v) if v is not None and pd.notna(v) else np.nan for v in list(raw)[:24]]

            tbl_data = {
                "Hour": idx.strftime("%H:00"),
                "Forecast (kW)": _fmt_series_display(pred.values, 2),
                "Weather-Corrected (kW)": _fmt_series_display(wc_pred.values if wc_pred is not None else [np.nan] * 24, 2),
                "Simulated PV Production (kW)": _fmt_series_display(actual.values, 2),
                "Error (kW)": _fmt_series_display(resid.values, 2),
                "Forecast Irradiance (W/m²)": _fmt_series_display(_opt_arr("forecast_irr"), 0),
                "Observed Irradiance (W/m²)": _fmt_series_display(_opt_arr("actual_irr"), 0),
                "Forecast Temperature (°C)": _fmt_series_display(_opt_arr("forecast_temp"), 1),
                "Observed Temperature (°C)": _fmt_series_display(_opt_arr("actual_temp"), 1),
            }
            if more_details:
                tbl_data["Forecast Cloud Cover (%)"] = _fmt_series_display(_opt_arr("forecast_cloud"), 0)
                tbl_data["Observed Cloud Cover (%)"] = _fmt_series_display(_opt_arr("actual_cloud"), 0)
                tbl_data["Forecast Humidity (%)"] = _fmt_series_display(_opt_arr("forecast_humidity"), 0)
                tbl_data["Observed Humidity (%)"] = _fmt_series_display(_opt_arr("actual_humidity"), 0)
                tbl_data["Forecast Wind Speed (m/s)"] = _fmt_series_display(_opt_arr("forecast_wind"), 2)
                tbl_data["Observed Wind Speed (m/s)"] = _fmt_series_display(_opt_arr("actual_wind"), 2)
                tbl_data["Forecast Atmospheric Dust (AOD 550 nm)"] = _fmt_series_display(_opt_arr("forecast_dust"), 2)
                tbl_data["Observed Atmospheric Dust (AOD 550 nm)"] = _fmt_series_display(_opt_arr("actual_dust"), 2)
                tbl_data["Forecast Precipitation Probability (%)"] = _fmt_series_display(_opt_arr("forecast_rain_prob"), 0)
                tbl_data["Observed Precipitation (mm)"] = _fmt_series_display(_opt_arr("actual_rain_mm"), 2)
            tbl = pd.DataFrame(tbl_data)
            st.dataframe(tbl, width="stretch", hide_index=True, height=280)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi(f"{f_kwh:,.2f} kWh", "Day-Ahead Forecast Energy", f"Issued {issued_day:%Y-%m-%d}", "#44556F", BLUE)
        with c2:
            kpi(f"{f_peak:,.2f} kW", "Forecast Peak", "Day-ahead peak", "#44556F", BLUE)
        with c3:
            kpi("Verification Pending", "Upcoming Day", "Simulated PV Production not available yet (N/A)", ORANGE, ORANGE)

        with st.container(key="card_hourly"):
            v_ch1, v_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with v_ch1:
                card_title(f"24-Hour Hourly Profile — Day-Ahead Forecast Only ({fmt_day(target_day)})")
            with v_ch2:
                ver_chart = chart_selector("ver_chart_mode", VER_CHART_MODES)
            show(fig_hourly_compare(idx, pred, None, target_day, chart_type=ver_chart, entry=entry))

        with st.container(key="card_table"):
            t_ch1, t_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with t_ch1:
                card_title(f"Hourly Comparison Table — {fmt_day(target_day)} (Upcoming Day — Production N/A)")
            with t_ch2:
                more_details = st.toggle("More details", value=False, key="ver_more_details")
            tbl_data = {
                "Hour": idx.strftime("%H:00"),
                "Forecast (kW)": _fmt_series_display(pred.values, 2),
                "Weather-Corrected (kW)": ["N/A"] * 24,
                "Simulated PV Production (kW)": ["N/A"] * 24,
                "Forecast Irradiance (W/m²)": _fmt_series_display(entry["forecast_irr"], 0),
                "Forecast Temperature (°C)": _fmt_series_display(entry["forecast_temp"], 1),
            }
            if more_details:
                tbl_data["Forecast Cloud Cover (%)"] = _fmt_series_display(entry.get("forecast_cloud") or [np.nan] * 24, 0)
                tbl_data["Forecast Humidity (%)"] = _fmt_series_display(entry.get("forecast_humidity") or [np.nan] * 24, 0)
                tbl_data["Forecast Wind Speed (m/s)"] = _fmt_series_display(entry.get("forecast_wind") or [np.nan] * 24, 2)
                tbl_data["Forecast Atmospheric Dust (AOD 550 nm)"] = _fmt_series_display(entry.get("forecast_dust") or [np.nan] * 24, 2)
                tbl_data["Forecast Precipitation Probability (%)"] = _fmt_series_display(entry.get("forecast_rain_prob") or [0.0] * 24, 0)
            tbl = pd.DataFrame(tbl_data)
            st.dataframe(tbl, width="stretch", hide_index=True, height=280)

    with st.container(key="card_seq_log"):
        s_ch1, s_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
        with s_ch1:
            card_title("Sequential Verification Log")
        with s_ch2:
            seq_more = st.toggle("More details", value=False, key="ver_seq_more_details")

        log_sig = sc._file_sig(sc.FORECAST_LOG_FILE)
        maint_sig = sc._file_sig(sc.MAINT_FILE)
        seq_df = _build_sequential_log_df(
            str(ctx.today.date()), log_sig, maint_sig, bool(seq_more),
            len(ver_dates), ver_dates[0] if ver_dates else "",
            verified, ver_dates,
        )
        st.dataframe(seq_df, width="stretch", hide_index=True)

    with st.expander("Metric Definitions & Verification Methodology", expanded=False):
        daylight_note = f", {ver_m['daylight_hours']} active hours for selected day" if ver_m is not None else ""
        mape_thr = ver_m["mape_threshold_kw"] if ver_m is not None else round(0.05 * float(ctx.cap), 1)
        mape_note = f", {ver_m['mape_valid_hours']} valid hours for selected day" if ver_m is not None else ""
        st.markdown(
            f"- **Production Data Type**: All plant output values represent **Simulated PV Production** from a physical `pvlib` model for a virtual **{ctx.cap:,.0f} kWp** solar plant (not physically measured SCADA data).\n"
            f"- **Accuracy (%)**: Computed strictly over active daylight hours (`Simulated PV > 0` or `Forecast > 0`{daylight_note}) as `max(0, 100 × (1 − Σ|Sim − Fcst| / max(ΣSim, ΣFcst)))`.\n"
            f"- **MAPE (%)**: Computed strictly over valid non-zero daytime hours where `Simulated PV ≥ 5%` of rated capacity (`≥ {mape_thr:.0f} kW`{mape_note}) to avoid division-by-zero distortion at dawn/dusk (`N/A` if no hour meets threshold).\n"
            f"- **Weather-Corrected Forecast**: Re-runs the XGBoost model using observed hourly weather to separate **Weather Forecast Error** (`Day-Ahead Forecast − Weather-Corrected`) from **Residual Performance Difference** (`Weather-Corrected − Simulated PV`)."
        )
        show_calc = st.toggle("More details (step-by-step calculation with selected day's values)", value=False, key="ver_method_more")
        if show_calc:
            if ver_calc is None or ver_calc["n_daylight"] == 0 or ver_calc["denom"] <= 0:
                st.info("Not enough active daylight generation data yet for the selected date to display a step-by-step numerical breakdown (available once daylight hours occur).")
            else:
                vc = ver_calc
                vm = vc["m"]
                vf = vc["m_fmt"]
                err_ratio_pct = (vc["abs_err_sum"] / vc["denom"]) * 100.0
                mape_line = (
                    f"- **MAPE (%)** *(over {vm['mape_valid_hours']} valid hours with Simulated PV ≥ {vm['mape_threshold_kw']:.0f} kW)*: "
                    f"`mean(|Sim − Fcst| / Sim) × 100%` = **`{vf['mape']}`**"
                    if pd.notna(vm["mape"])
                    else f"- **MAPE (%)**: `N/A` (no hour reached the ≥ `{vm['mape_threshold_kw']:.0f} kW` threshold yet)"
                )
                r2_line = (
                    f"- **R²**: `1 − (SS_res / SS_tot)` = `1 − ({vc['ss_res']:,.1f} / {vc['ss_tot']:,.1f})` = **`{vf['r2']}`**"
                    if pd.notna(vm["r2"]) and vc["ss_tot"] > 0
                    else "- **R²**: `N/A` (insufficient variance across active hours yet)"
                )
                wc_section = ""
                if pd.notna(vc["wc_kwh"]) and pd.notna(vc["sim_kwh"]):
                    w_diff = vc["fc_comp_kwh"] - vc["wc_kwh"]
                    r_diff = vc["wc_kwh"] - vc["sim_kwh"]
                    wc_section = (
                        f"\n\n**3. Weather-Corrected Decomposition ({vc['date']}):**\n"
                        f"- **Day-Ahead Forecast (compared hours)**: `{vc['fc_comp_kwh']:,.2f} kWh`\n"
                        f"- **Weather-Corrected Forecast** *(XGBoost on observed weather)*: `{vc['wc_kwh']:,.2f} kWh` "
                        f"→ **Weather Forecast Difference** (`Fcst − Weather-Corr`) = **`{w_diff:+,.2f} kWh`**\n"
                        f"- **Simulated PV Production** *(`pvlib` on observed weather)*: `{vc['sim_kwh']:,.2f} kWh` "
                        f"→ **Residual Performance Difference** (`Weather-Corr − Sim PV`) = **`{r_diff:+,.2f} kWh`**"
                    )
                st.markdown(
                    f"---\n"
                    f"#### Step-by-Step Numerical Breakdown — `{vc['date']}`\n\n"
                    f"**1. Given Data (Active Daylight Hours):**\n"
                    f"- Active daylight hours (`N`, where `Simulated PV > 0` or `Forecast > 0`): **`{vc['n_daylight']}` hours**\n"
                    f"- Valid non-zero hours for MAPE (`Simulated PV ≥ {vm['mape_threshold_kw']:.0f} kW`): **`{vm['mape_valid_hours']}` hours**\n"
                    f"- `Σ Forecast` = **`{vc['sum_fc']:,.2f} kWh`**\n"
                    f"- `Σ Simulated PV` = **`{vc['sum_sim']:,.2f} kWh`**\n"
                    f"- `max(Σ Sim, Σ Fcst)` = **`{vc['denom']:,.2f} kWh`**\n"
                    f"- `Σ |Sim − Fcst|` = **`{vc['abs_err_sum']:,.2f} kWh`**\n"
                    f"- `SS_res = Σ (Sim − Fcst)²` = **`{vc['ss_res']:,.1f}`** · `SS_tot = Σ (Sim − mean(Sim))²` = **`{vc['ss_tot']:,.1f}`**\n\n"
                    f"**2. Metric Calculations:**\n"
                    f"- **Accuracy (%)**: `max(0, 100 × (1 − {vc['abs_err_sum']:,.2f} / {vc['denom']:,.2f}))` "
                    f"= `100 − {err_ratio_pct:.2f}%` = **`{vf['accuracy']}`**\n"
                    f"- **MAE (kW)**: `Σ |Sim − Fcst| / N` = `{vc['abs_err_sum']:,.2f} / {vc['n_daylight']}` = **`{vf['mae']}`**\n"
                    f"- **RMSE (kW)**: `√(SS_res / N)` = `√({vc['ss_res']:,.1f} / {vc['n_daylight']})` = **`{vf['rmse']}`**\n"
                    f"{mape_line}\n"
                    f"{r2_line}"
                    f"{wc_section}"
                )


def page_alerts(ctx):
    verified, _ = ensure_sequential_log(ctx)
    X_tmw, _, _ = tomorrow_weather(ctx)
    pred_tmw = sc.predict(ctx.model, X_tmw, ctx.meta["features"])
    pred_tmw = sc.apply_soiling_to_prediction(pred_tmw, ctx.tomorrow)

    clim_tbl = get_clear_sky_clim()
    rows_daily = []
    for t_str, e in verified.items():
        d_ts = pd.Timestamp(t_str)
        if d_ts > ctx.today:
            continue
        f_arr = np.asarray(e["forecast_kw"], dtype=float)
        f_max = float(np.nanmax(f_arr))
        if e.get("actual_kw") is not None:
            a_arr = np.asarray(e["actual_kw"], dtype=float)
            t_arr = np.asarray(e["actual_temp"], dtype=float)
            i_arr = np.asarray(e["actual_irr"], dtype=float)
            d_arr = np.asarray(e.get("actual_dust") or e.get("forecast_dust") or [0.20] * 24, dtype=float)
            c_arr = np.asarray(e.get("actual_cloud") or e.get("forecast_cloud") or [np.nan] * 24, dtype=float)
            a_max = float(np.nanmax(a_arr)) if np.any(~np.isnan(a_arr)) else np.nan
            dev = (f_max - a_max) / a_max * 100.0 if pd.notna(a_max) and a_max > 0 else np.nan
        else:
            t_arr = np.asarray(e["forecast_temp"], dtype=float)
            i_arr = np.asarray(e["forecast_irr"], dtype=float)
            d_arr = np.asarray(e.get("forecast_dust") or [0.20] * 24, dtype=float)
            c_arr = np.asarray(e.get("forecast_cloud") or [np.nan] * 24, dtype=float)
            a_max, dev = np.nan, np.nan
        doy = min(int(d_ts.dayofyear), 365)
        cs_row = clim_tbl.values[doy - 1]
        valid_i = ~np.isnan(i_arr)
        cs_sum = float(np.sum(cs_row[valid_i])) if np.any(valid_i) else 0.0
        kt_val = float(np.nansum(i_arr) / cs_sum) if cs_sum > 0 else 0.80
        mean_dust = float(np.nanmean(d_arr)) if np.any(~np.isnan(d_arr)) else 0.20
        day_c_mask = (cs_row > 20.0) & (~np.isnan(c_arr))
        c_swing = float(np.max(c_arr[day_c_mask]) - np.min(c_arr[day_c_mask])) if np.any(day_c_mask) else np.nan
        rp_arr = np.asarray(e.get("forecast_rain_prob") or [0.0] * 24, dtype=float)
        rm_arr = np.asarray([v if v is not None else 0.0 for v in (e.get("actual_rain_mm") or [0.0] * 24)], dtype=float)
        rp_max = float(np.nanmax(rp_arr)) if np.any(~np.isnan(rp_arr)) else 0.0
        rm_sum = float(np.nansum(rm_arr)) if np.any(~np.isnan(rm_arr)) else 0.0
        wet_h = [h for h in range(min(24, len(rp_arr))) if (pd.notna(rp_arr[h]) and rp_arr[h] >= sc.RAIN_PROB_ALERT_PCT / 2) or (h < len(rm_arr) and pd.notna(rm_arr[h]) and rm_arr[h] > 0.0)]
        r_win = f"{min(wet_h):02d}:00–{(max(wet_h) + 1) % 24:02d}:00" if wet_h else ""
        rows_daily.append(pd.DataFrame({
            "Forecast kW": [f_max], "Reference kW": [a_max],
            "Max Temp": [float(np.nanmax(t_arr))], "Mean Dust": [mean_dust],
            "Deviation %": [dev], "Clear-sky index": [kt_val],
            "Cloud Swing": [c_swing],
            "Rain Prob %": [rp_max],
            "Rain mm": [rm_sum],
            "Rain Window": [r_win],
        }, index=[d_ts]))
    rows_daily.append(forecast_daily_row(X_tmw, sc.apply_maintenance_to_prediction(pred_tmw, ctx.tomorrow),
                                         with_rain=True))
    daily_all = pd.concat(rows_daily).sort_index()

    avail = [d.date() for d in daily_all.index]
    min_alr_d = avail[0]
    max_alr_d = (ctx.today + pd.Timedelta(days=365)).date()
    if "_jump_alr_date" in st.session_state:
        st.session_state["alr_date"] = st.session_state.pop("_jump_alr_date")
    day_col, date_col = st.columns([3.2, 1], vertical_alignment="center")
    with date_col:
        picked = st.date_input("Select 24-Hour Day", value=avail[-1], min_value=min_alr_d, max_value=max_alr_d,
                               format="YYYY-MM-DD", key="alr_date")
    day = pd.Timestamp(picked)
    day_str = day.strftime("%Y-%m-%d")
    with day_col:
        with st.container(key="card_head"):
            header("Alerts & Operational Status", f"{sc.STATION['name']} &nbsp;·&nbsp; {fmt_day(day)}")

    if day in daily_all.index:
        day_row_df = daily_all.loc[[day]]
    else:
        day_row_df = pd.DataFrame({
            "Forecast kW": [np.nan], "Reference kW": [np.nan],
            "Max Temp": [np.nan], "Mean Dust": [np.nan],
            "Deviation %": [np.nan], "Clear-sky index": [np.nan],
        }, index=[day])
    day_alerts = sc.build_alerts(day_row_df, ctx.dust_thr)
    maint_sched = sc.load_maintenance()
    soiling_day = sc.compute_soiling_state(day)
    soil_col = RED if soiling_day["color"] == "red" else (ORANGE if soiling_day["color"] == "orange" else GREEN)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(f"{len(day_alerts)}", f"Active Alerts on {day:%d-%b}",
            day_alerts["Type"].iloc[0] if len(day_alerts) else "All clear",
            ORANGE if len(day_alerts) else GREEN, ORANGE if len(day_alerts) else GREEN)
    with c2:
        kpi(f"{soiling_day['cleanliness_pct']:.1f} %", "Estimated Panel Cleanliness",
            f"-{soiling_day['loss_pct']:.1f}% estimated soiling loss ({soiling_day['level']})" if soiling_day["loss_pct"] > 0 else "0.0% estimated soiling loss",
            soil_col, soil_col)
    with c3:
        max_t = float(day_row_df.loc[day, "Max Temp"]) if pd.notna(day_row_df.loc[day, "Max Temp"]) else np.nan
        kpi(f"{max_t:.2f} °C" if pd.notna(max_t) else "N/A", "Max Temperature",
            f"Heat Alert >= {sc.HEAT_ALERT_C:.0f}°C" if pd.notna(max_t) and max_t >= sc.HEAT_ALERT_C else ("Normal thermal range" if pd.notna(max_t) else "Future date (weather pending)"),
            RED if pd.notna(max_t) and max_t >= sc.HEAT_ALERT_C else GREEN, BLUE)
    with c4:
        dust_val = float(day_row_df.loc[day, "Mean Dust"]) if pd.notna(day_row_df.loc[day, "Mean Dust"]) else np.nan
        kpi(f"{dust_val:.2f}" if pd.notna(dust_val) else "N/A", "Atmospheric AOD (550 nm)",
            f"Elevated AOD >= {ctx.dust_thr:.2f} (airborne proxy)" if pd.notna(dust_val) and dust_val >= ctx.dust_thr else ("Airborne proxy · not direct panel dust" if pd.notna(dust_val) else "Future date (weather pending)"),
            ORANGE if pd.notna(dust_val) and dust_val >= ctx.dust_thr else GREEN, BLUE)

    with st.container(key="card_table"):
        card_title(f"Alerts for {fmt_day(day)}")
        if len(day_alerts) == 0:
            st.markdown(f'<div class="alert-item"><span class="ic" style="color:{GREEN}">✔</span>'
                        f'<span class="tx">No weather or operational alerts triggered for this 24-hour period.</span></div>',
                        unsafe_allow_html=True)
        else:
            for _, a in day_alerts.iterrows():
                color = ORANGE if a["Severity"] == "Warning" else BLUE
                icon = "🛠" if ("Maintenance" in a["Type"] or "Cleaning" in a["Type"]) else ("⚠" if a["Severity"] == "Warning" else "ℹ")
                st.markdown(f'<div class="alert-item"><span class="ic" style="color:{color}">{icon}</span>'
                            f'<span class="tx"><span class="tt" style="color:{color}">{a["Type"]} ({a["Severity"]})</span><br>'
                            f'{a["Details"]}</span></div>', unsafe_allow_html=True)

    with st.container(key="card_maint"):
        card_title("PV System Maintenance & Panel Cleaning Scheduler")
        if "maint_feedback" in st.session_state:
            fb_kind, fb_msg = st.session_state.pop("maint_feedback")
            getattr(st, fb_kind)(fb_msg)

        # Optimal maintenance timing recommendations (minimizing solar energy production loss)
        opt_win = sc.suggest_optimal_maintenance_windows(pred_tmw)
        if opt_win is not None:
            st.markdown(
                f'<div style="background:#EEF4FC;border:1px solid {BORDER};border-left:4px solid {GREEN};'
                f'padding:.75rem 1rem;border-radius:3px;margin-bottom:.9rem;">'
                f'<div style="font-size:.86rem;font-weight:700;color:{NAVY};margin-bottom:.3rem;">'
                f'Recommended Optimal Maintenance Windows (Minimum Energy Loss · Based on Tomorrow\'s Forecast)</div>'
                f'<div style="font-size:.86rem;color:#2B3A55;line-height:1.55;">'
                f'• <b style="color:{GREEN};">Best Zero-Loss Off-Peak Window:</b> <b>{opt_win["off_peak_label"]}</b> '
                f'(Estimated production loss: <b>0.0 kWh</b> — ideal for panel cleaning & inverter work)<br>'
                f'• <b style="color:{BLUE};">Lowest-Loss 2-Hour Daylight Window:</b> <b>{opt_win["daylight_label"]}</b> '
                f'(Estimated loss: <b>{opt_win["daylight_loss_kwh"]:,.1f} kWh</b> · {opt_win["daylight_loss_pct"]:.1f}% of daily energy)<br>'
                f'• <b style="color:{ORANGE};">Peak Production Period to Avoid:</b> <b>{opt_win["peak_label"]}</b> '
                f'(Outage during peak hours loses up to <b>{opt_win["peak_loss_kwh"]:,.1f} kWh</b>)'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        r1_d, r1_type, r1_mode, r1_sh, r1_sm, r1_eh, r1_em = st.columns(
            [1.05, 1.45, 1.45, 0.58, 0.58, 0.58, 0.58], vertical_alignment="bottom"
        )
        with r1_d:
            maint_picked = st.date_input(
                "Maintenance Date",
                value=picked,
                min_value=min_alr_d,
                max_value=max_alr_d,
                format="YYYY-MM-DD",
                key="maint_target_date",
            )
        maint_ts = pd.Timestamp(maint_picked)
        maint_str = maint_ts.strftime("%Y-%m-%d")
        cur_m = maint_sched.get(maint_str, {})
        default_mtype = sc.maint_type_of(cur_m) if cur_m else sc.MAINT_TYPE_CLEANING
        default_note = cur_m.get("note", "Scheduled panel cleaning" if default_mtype == sc.MAINT_TYPE_CLEANING else "Scheduled general maintenance & system inspection")
        default_all_day = cur_m.get("all_day", False)
        default_sh = int(cur_m.get("start_hour", opt_win["daylight_start"] if opt_win else 6)) if not default_all_day else 6
        default_sm = int(cur_m.get("start_minute", 0)) if not default_all_day else 0
        default_eh = int(cur_m.get("end_hour", opt_win["daylight_end"] if opt_win else 8)) if not default_all_day else 8
        default_em = int(cur_m.get("end_minute", 0)) if not default_all_day else 0

        type_opts = ["Panel Cleaning (resets est. soiling)", "General Maintenance (soiling unchanged)"]
        with r1_type:
            maint_type_choice = st.selectbox(
                "Operation Type",
                options=type_opts,
                index=0 if default_mtype == sc.MAINT_TYPE_CLEANING else 1,
                key=f"maint_type_{maint_str}",
            )
        sel_mtype = sc.MAINT_TYPE_CLEANING if maint_type_choice.startswith("Panel Cleaning") else sc.MAINT_TYPE_GENERAL

        hour_opts = list(range(24))
        min_opts = list(range(60))
        with r1_mode:
            maint_scope = st.selectbox(
                "Duration",
                options=["Specific Time Window (Hour & Min)", "Full Day (24 Hours — 00:00–23:59)"],
                index=1 if default_all_day else 0,
                key=f"maint_scope_{maint_str}",
            )
        is_all_day = maint_scope.startswith("Full Day")
        if is_all_day:
            with r1_sh:
                st.selectbox("From H", options=[0], format_func=lambda h: f"{h:02d}", disabled=True, key=f"maint_ad_sh_{maint_str}")
            with r1_sm:
                st.selectbox("From M", options=[0], format_func=lambda m: f"{m:02d}", disabled=True, key=f"maint_ad_sm_{maint_str}")
            with r1_eh:
                st.selectbox("To H", options=[23], format_func=lambda h: f"{h:02d}", disabled=True, key=f"maint_ad_eh_{maint_str}")
            with r1_em:
                st.selectbox("To M", options=[59], format_func=lambda m: f"{m:02d}", disabled=True, key=f"maint_ad_em_{maint_str}")
            start_hr, start_min, end_hr, end_min = 0, 0, 23, 59
        else:
            with r1_sh:
                start_hr = st.selectbox(
                    "From H",
                    options=hour_opts,
                    index=min(default_sh, 23),
                    format_func=lambda h: f"{h:02d}",
                    key=f"maint_sh_{maint_str}",
                )
            with r1_sm:
                start_min = st.selectbox(
                    "From M",
                    options=min_opts,
                    index=min(default_sm, 59),
                    format_func=lambda m: f"{m:02d}",
                    key=f"maint_sm_{maint_str}",
                )
            with r1_eh:
                end_hr = st.selectbox(
                    "To H",
                    options=hour_opts,
                    index=min(default_eh, 23),
                    format_func=lambda h: f"{h:02d}",
                    key=f"maint_eh_{maint_str}",
                )
            with r1_em:
                end_min = st.selectbox(
                    "To M",
                    options=min_opts,
                    index=min(default_em, 59),
                    format_func=lambda m: f"{m:02d}",
                    key=f"maint_em_{maint_str}",
                )

        # Estimate energy loss for the selected window using forecast (if date is in log or tomorrow)
        ref_pred_for_loss = pred_tmw
        if maint_str in verified and verified[maint_str].get("forecast_kw") is not None:
            ref_pred_for_loss = pd.Series(
                np.asarray(verified[maint_str]["forecast_kw"], dtype=float),
                index=pd.date_range(maint_ts, periods=24, freq="h"),
            )
        est_loss_kwh, est_loss_pct = sc.estimate_window_energy_loss(
            ref_pred_for_loss, all_day=is_all_day,
            start_hour=start_hr, start_minute=start_min, end_hour=end_hr, end_minute=end_min,
        )
        st.caption(
            f"Estimated energy loss for selected window ({'00:00–23:59' if is_all_day else f'{start_hr:02d}:{start_min:02d}–{end_hr:02d}:{end_min:02d}'}): "
            f"**{est_loss_kwh:,.1f} kWh** ({est_loss_pct:.1f}% of reference daily forecast)."
        )

        r2_note, r2_add = st.columns([3.85, 1.55], vertical_alignment="bottom")
        with r2_note:
            maint_note = st.text_input(
                f"Operation note ({maint_str})",
                value=default_note,
                key=f"maint_note_{maint_str}",
            )
        with r2_add:
            btn_lbl = "Schedule Panel Cleaning" if sel_mtype == sc.MAINT_TYPE_CLEANING else "Schedule General Maint."
            if st.button(btn_lbl, type="primary", width="stretch", key="btn_add_maint"):
                sc.add_maintenance_date(
                    maint_ts,
                    maint_note,
                    all_day=is_all_day,
                    start_hour=start_hr,
                    start_minute=start_min,
                    end_hour=end_hr,
                    end_minute=end_min,
                    maint_type=sel_mtype,
                )
                st.session_state["_jump_alr_date"] = maint_picked
                st.rerun()

        if maint_sched:
            st.markdown(
                f'<div style="font-size:.92rem;font-weight:700;color:{NAVY};margin:1rem 0 .45rem 0">'
                f'Scheduled Maintenance & Panel Cleaning Items ({len(maint_sched)})</div>',
                unsafe_allow_html=True,
            )
            for m_date in sorted(maint_sched.keys()):
                m_info = maint_sched[m_date]
                m_ts = pd.Timestamp(m_date)
                m_all = m_info.get("all_day", True)
                m_done = bool(m_info.get("completed", False))
                m_type = sc.maint_type_of(m_info)
                m_lbl = sc.maint_type_label(m_info)
                win_s = sc.format_maint_window(m_info)
                win_txt = "Full Day (24h · 00:00–23:59)" if m_all else f"Window {win_s}"
                can_cmp, cmp_reason = sc.can_complete_maintenance(m_info)

                if m_done:
                    if m_type == sc.MAINT_TYPE_CLEANING:
                        imp_txt = "Panel Cleaning Confirmed (Estimated Soiling Reset to 0.0% · System Online)"
                        m_status = "✔ Completed · Panel Cleaning"
                    else:
                        imp_txt = "General Maintenance Confirmed (Estimated Soiling Unchanged · System Online)"
                        m_status = "✔ Completed · General Maintenance"
                    st_col = GREEN
                    m_icon = "✔"
                else:
                    imp_txt = "0.0 kW (24h System Offline)" if m_all else f"Curtailed during {win_s}"
                    m_icon = "🧹" if m_type == sc.MAINT_TYPE_CLEANING else "🛠"
                    if m_ts < ctx.today:
                        m_status = f"Past {m_lbl} (Unconfirmed)"
                        st_col = "#6B7C99"
                    elif m_ts == ctx.today:
                        m_status = f"Active Today · {m_lbl}"
                        st_col = ORANGE
                    elif m_ts == ctx.tomorrow:
                        m_status = f"Scheduled Tomorrow · {m_lbl}"
                        st_col = ORANGE
                    else:
                        m_status = f"Upcoming · {m_lbl}"
                        st_col = BLUE
                rec_at = m_info.get("created_at", "").replace("T", " ")
                note_txt = m_info.get("note", "")

                show_complete_btn = not m_done
                if show_complete_btn:
                    item_col, cmp_col, rm_col = st.columns([3.55, 1.05, 0.95], vertical_alignment="center")
                else:
                    item_col, rm_col = st.columns([4.6, 0.95], vertical_alignment="center")
                    cmp_col = None

                with item_col:
                    st.markdown(
                        f'<div style="background:{FIELD};border:1px solid {BORDER};border-left:4px solid {st_col};'
                        f'padding:.6rem .9rem;border-radius:2px;margin-bottom:.35rem">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem">'
                        f'<span style="font-weight:700;color:{NAVY};font-size:.96rem">{m_icon} {m_date} &nbsp;·&nbsp; '
                        f'<span style="color:{BLUE}">{m_lbl}</span> &nbsp;·&nbsp; '
                        f'<span style="color:{GREEN if m_done else ORANGE}">{win_txt}</span></span>'
                        f'<span class="badge" style="background:{st_col}18;color:{st_col};border:1px solid {st_col}">{m_status}</span>'
                        f'</div>'
                        f'<div style="font-size:.86rem;color:#44556F;margin-top:.22rem">'
                        f'<b>Impact:</b> {imp_txt} &nbsp;·&nbsp; <b>Note:</b> {note_txt} '
                        f'<span style="color:#6B7C99">({rec_at})</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                if cmp_col is not None:
                    with cmp_col:
                        if st.button(
                            "Complete", icon=":material/check_circle:", type="primary", width="stretch",
                            key=f"btn_cmp_maint_{m_date}", disabled=not can_cmp,
                            help=cmp_reason if not can_cmp else (
                                "Confirm completion (resets estimated soiling)"
                                if m_type == sc.MAINT_TYPE_CLEANING
                                else "Confirm completion (does not reset estimated soiling)"
                            ),
                        ):
                            ok_c, msg_c, _ = sc.complete_maintenance_date(m_date)
                            st.session_state["maint_feedback"] = ("success" if ok_c else "warning", msg_c)
                            st.rerun()
                with rm_col:
                    if st.button("Remove", icon=":material/delete:", width="stretch", key=f"btn_rm_maint_{m_date}"):
                        sc.remove_maintenance_date(m_date)
                        for k_pref in ("maint_type_", "maint_scope_", "maint_sh_", "maint_sm_", "maint_eh_", "maint_em_", "maint_note_"):
                            st.session_state.pop(f"{k_pref}{m_date}", None)
                        st.rerun()
        else:
            st.markdown(
                f'<div class="small" style="margin-top:.65rem">No scheduled maintenance records currently active.</div>',
                unsafe_allow_html=True,
            )


def page_reports(ctx):
    verified, _ = ensure_sequential_log(ctx)
    if not verified:
        with st.container(key="card_head"):
            header("Reports", "No forecast history is available yet.")
        return

    date_options = sorted(verified)
    tomorrow_key = ctx.tomorrow.strftime("%Y-%m-%d")
    default_index = date_options.index(tomorrow_key) if tomorrow_key in date_options else len(date_options) - 1
    day_col, date_col = st.columns([3.2, 1], vertical_alignment="center")
    with date_col:
        with st.container(key="card_reports_date"):
            picked = st.date_input("Report Date", value=pd.Timestamp(date_options[default_index]).date(),
                                   min_value=pd.Timestamp(date_options[0]).date(), max_value=pd.Timestamp(date_options[-1]).date(),
                                   format="YYYY-MM-DD", key="report_date", label_visibility="collapsed")
    day_key = pd.Timestamp(picked).strftime("%Y-%m-%d")
    if day_key not in verified:
        with day_col:
            with st.container(key="card_reports_head"):
                header("Reports")
        st.info("No saved report exists for that date yet.")
        return
    entry = verified[day_key]
    day = pd.Timestamp(day_key)
    idx = pd.date_range(day, periods=24, freq="h", name="Datetime")
    clim = get_clear_sky_clim()

    def entry_values(key):
        values = entry.get(key)
        values = list(values) if isinstance(values, (list, tuple, np.ndarray)) else []
        out = [float(v) if v is not None and pd.notna(v) else np.nan for v in values[:24]]
        return out + [np.nan] * max(0, 24 - len(out))

    current_res = st.session_state.get("fc_result") if day == ctx.tomorrow and st.session_state.get("fc_day") == day else None
    if current_res is not None and "fc_base" in st.session_state:
        base_X, _ = st.session_state["fc_base"]
        Xday, pred, _, clear, _ = scenario_forecast(ctx, base_X, current_res)
    else:
        Xday = pd.DataFrame({
            "Irradiance": entry_values("forecast_irr"),
            "Temperature": entry_values("forecast_temp"),
            "Cloud Cover": entry_values("forecast_cloud"),
            "Humidity": entry_values("forecast_humidity"),
            "Wind Speed": entry_values("forecast_wind"),
            "Dust": entry_values("forecast_dust"),
            "Rain Prob": entry_values("forecast_rain_prob"),
            "Hour": idx.hour,
            "Day of Year": idx.dayofyear,
        }, index=idx)
        Xday["Clear Sky Irradiance"] = [clim.values[min(ts.dayofyear, 365) - 1, ts.hour] for ts in idx]
        Xday["Rain mm"] = [np.nan] * 24
        pred = pd.Series(np.asarray(entry_values("forecast_kw"), dtype=float), index=idx, name="Forecast (kW)")
        clear = sc.predict(ctx.model, sc.clear_sky_inputs(Xday), ctx.meta["features"])

    actual = None
    actual_inputs = None
    wc_pred = None
    if entry.get("actual_kw") is not None:
        actual = pd.Series(np.asarray(entry_values("actual_kw"), dtype=float), index=idx, name="Simulated PV Production (kW)")
        actual_inputs = pd.DataFrame({
            "Irradiance": entry_values("actual_irr"),
            "Temperature": entry_values("actual_temp"),
            "Cloud Cover": entry_values("actual_cloud"),
            "Humidity": entry_values("actual_humidity"),
            "Wind Speed": entry_values("actual_wind"),
            "Dust": entry_values("actual_dust"),
            "Rain mm": entry_values("actual_rain_mm"),
        }, index=idx)
        if not actual.notna().any():
            actual = None
            actual_inputs = None
        else:
            wc_pred = sc.compute_weather_corrected_forecast(ctx.model, ctx.meta["features"], entry, clim, day)

    is_today_live = (actual is not None) and (day == ctx.today)
    is_future_or_pending = actual is None
    na_prod_lbl = "Pending" if is_future_or_pending else "Not Available"

    inputs = current_res["inputs"] if current_res is not None else sc.day_params(Xday)
    issues = current_res.get("issues", []) if current_res is not None else []
    warnings = current_res.get("warnings", []) if current_res is not None else []
    main_cond, sub_cond, _ = sc.describe_day_state(Xday, pred, inputs, issues, warnings)
    kpis = forecast_kpis(pred, Xday)
    kpis["State"] = f"{main_cond} — Verification Pending" if is_future_or_pending else main_cond

    # Daily Summary & Diagnosis
    fc_total_kwh = float(pred.sum())
    if actual is not None:
        diag = sc.diagnose_deviation(
            actual.values, pred.values,
            entry["actual_irr"], entry["forecast_irr"],
            sc.DEVIATION_ALERT_PCT,
            target_date=day,
            entry=entry,
            dust_thr=ctx.dust_thr,
            weather_corrected_kw=wc_pred.values if wc_pred is not None else None,
            is_preliminary=is_today_live,
        )
        valid_hrs = actual.notna()
        sim_total_kwh = float(actual[valid_hrs].sum())
        wc_total_kwh = float(wc_pred[valid_hrs].sum()) if (wc_pred is not None and wc_pred[valid_hrs].notna().any()) else float("nan")
        resid_kwh = (wc_total_kwh - sim_total_kwh) if np.isfinite(wc_total_kwh) else float("nan")
        diag_text = diag["status"]
        decision_text = diag["action"]
        fc_energy_str = f"{fc_total_kwh:,.1f} kWh" + (f" (full 24h; {float(pred[valid_hrs].sum()):,.1f} kWh elapsed)" if is_today_live else "")
        wc_energy_str = f"{wc_total_kwh:,.1f} kWh" if np.isfinite(wc_total_kwh) else "Not Available"
        sim_energy_str = f"{sim_total_kwh:,.1f} kWh (Simulated)"
        resid_str = f"{resid_kwh:+,.1f} kWh" if np.isfinite(resid_kwh) else "Not Available"
    else:
        m_info = sc.load_maintenance().get(day_key)
        op = sc.operational_decision(fc_total_kwh, ctx.thresholds, maint_info=m_info)
        diag_text = f"{main_cond} — Verification Pending (Upcoming Day)"
        decision_text = op["action"]
        fc_energy_str = f"{fc_total_kwh:,.1f} kWh"
        wc_energy_str = "Pending"
        sim_energy_str = "Pending (Simulated PV — Virtual Plant)"
        resid_str = "Pending"

    daily_summary = {
        "date": day.strftime("%Y-%m-%d"),
        "forecast_energy": fc_energy_str,
        "wc_energy": wc_energy_str,
        "sim_energy": sim_energy_str,
        "residual_diff": resid_str,
        "diagnosis": diag_text,
        "decision": decision_text,
    }

    compare_period = int(actual.notna().sum()) if actual is not None else 0
    if is_future_or_pending:
        state_col_vals = [f"{main_cond} — Verification Pending"] * 24
        summary_note = f"State: {main_cond} — Verification Pending · Simulated PV production pending (virtual {ctx.cap:,.0f} kWp plant)"
    elif is_today_live:
        state_col_vals = [
            f"{main_cond} — Preliminary Verification" if pd.notna(actual.iloc[h]) else f"{main_cond} — Verification Pending"
            for h in range(24)
        ]
        summary_note = (
            f"Preliminary Verification ({compare_period}/24 hours) · State: {main_cond} ({sub_cond}) · "
            f"Simulated PV production (virtual {ctx.cap:,.0f} kWp plant)"
        )
    else:
        state_col_vals = [f"{main_cond} ({sub_cond})"] * 24
        summary_note = (
            f"Final Verification (24/24 hours) · State: {main_cond} ({sub_cond}) · "
            f"Simulated PV production (virtual {ctx.cap:,.0f} kWp plant)"
        )
    note = (summary_note + " · Forecast inputs: " +
            ", ".join(f"{sc.PARAM_SPECS[k][0].split(' (')[0]} = {v}" for k, v in inputs.items()))

    err_vals = (pred.values - actual.values) if actual is not None else [np.nan] * 24
    wc_vals = wc_pred.values if wc_pred is not None else [np.nan] * 24

    table_data = {
        "Date": idx.strftime("%Y-%m-%d"),
        "Hour": idx.strftime("%H:%M"),
        "Forecast (kW)": _fmt_series_display(pred.values, 2, na_prod_lbl),
        "Weather-Corrected (kW)": _fmt_series_display(wc_vals, 2, na_prod_lbl),
        "Simulated PV Production (kW)": _fmt_series_display(actual.values if actual is not None else [np.nan] * 24, 2, na_prod_lbl),
        "Error (kW)": _fmt_series_display(err_vals, 2, na_prod_lbl),
        "State": state_col_vals,
        "Production Data Type": ["Simulated (Virtual Plant)"] * 24,
        "Forecast Irradiance (W/m²)": _fmt_series_display(Xday["Irradiance"].values, 0, "Not Available"),
        "Observed Irradiance (W/m²)": _fmt_series_display(actual_inputs["Irradiance"].values if actual_inputs is not None else [np.nan] * 24, 0, na_prod_lbl),
        "Forecast Temperature (°C)": _fmt_series_display(Xday["Temperature"].values, 1, "Not Available"),
        "Observed Temperature (°C)": _fmt_series_display(actual_inputs["Temperature"].values if actual_inputs is not None else [np.nan] * 24, 1, na_prod_lbl),
        "Forecast Cloud Cover (%)": _fmt_series_display(Xday["Cloud Cover"].values, 0, "Not Available"),
        "Observed Cloud Cover (%)": _fmt_series_display(actual_inputs["Cloud Cover"].values if actual_inputs is not None else [np.nan] * 24, 0, na_prod_lbl),
        "Forecast Humidity (%)": _fmt_series_display(Xday["Humidity"].values, 0, "Not Available"),
        "Observed Humidity (%)": _fmt_series_display(actual_inputs["Humidity"].values if actual_inputs is not None else [np.nan] * 24, 0, na_prod_lbl),
        "Forecast Wind Speed (m/s)": _fmt_series_display(Xday["Wind Speed"].values, 2, "Not Available"),
        "Observed Wind Speed (m/s)": _fmt_series_display(actual_inputs["Wind Speed"].values if actual_inputs is not None else [np.nan] * 24, 2, na_prod_lbl),
        "Forecast Atmospheric Dust (AOD 550 nm)": _fmt_series_display(Xday["Dust"].values, 2, "Not Available"),
        "Observed Atmospheric Dust (AOD 550 nm)": _fmt_series_display(actual_inputs["Dust"].values if actual_inputs is not None else [np.nan] * 24, 2, na_prod_lbl),
        "Forecast Precipitation Probability (%)": _fmt_series_display(Xday["Rain Prob"].values, 0, "Not Available"),
        "Observed Precipitation (mm)": _fmt_series_display(actual_inputs["Rain mm"].values if actual_inputs is not None else [np.nan] * 24, 2, na_prod_lbl),
    }
    table = pd.DataFrame(table_data)

    with day_col:
        with st.container(key="card_reports_head"):
            header("Reports", f"{sc.STATION['name']}")

    # Daily Executive Summary Card (at top of report)
    with st.container(key="card_daily_summary"):
        card_title(f"Daily Summary — {fmt_day(day)}")
        summary_df = pd.DataFrame([
            {"Item": "Date", "Value": daily_summary["date"]},
            {"Item": "Day-Ahead Forecasted Energy", "Value": daily_summary["forecast_energy"]},
            {"Item": "Weather-Corrected Forecast Energy", "Value": daily_summary["wc_energy"]},
            {"Item": "Simulated PV Production (Data Type: Simulated)", "Value": daily_summary["sim_energy"]},
            {"Item": "Residual Performance Difference", "Value": daily_summary["residual_diff"]},
            {"Item": "Diagnosis", "Value": daily_summary["diagnosis"]},
            {"Item": "Recommended Decision", "Value": daily_summary["decision"]},
        ])
        st.dataframe(summary_df, width="stretch", hide_index=True)

    with st.container(key="card_report"):
        t_col, tog_col, b1, b2 = st.columns([2.35, 1.25, 0.95, 0.95], vertical_alignment="center")
        with t_col:
            card_title(f"Hourly Report — {fmt_day(day)}")
        with tog_col:
            details = st.toggle("Show weather details", value=False, key="report_details")
        b1.download_button(
            "Download PDF",
            data=lambda: sc.make_pdf(
                day, kpis, Xday, pred, clear, actual,
                note if details else summary_note, actual_inputs,
                include_details=details, weather_corrected=wc_pred,
                daily_summary=daily_summary, is_preliminary=is_today_live,
            ),
            file_name=f"solar_report_{day:%Y-%m-%d}.pdf", mime="application/pdf",
            type="primary", width="stretch", key="pdf_rep",
        )
        b2.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"solar_report_{day:%Y-%m-%d}.csv", mime="text/csv", width="stretch")
        default_cols = [
            "Date", "Hour", "Forecast (kW)", "Weather-Corrected (kW)",
            "Simulated PV Production (kW)", "Error (kW)", "State",
        ]
        extra_cols = [c for c in table.columns if c not in default_cols]
        st.dataframe(table[default_cols + (extra_cols if details else [])], width="stretch", hide_index=True, height=520)


def page_settings(ctx):
    with st.container(key="card_head"):
        header("Settings", "Virtual PV plant specifications, data sources, model & evaluation methodology")
    m = ctx.meta
    soiling = sc.compute_soiling_state(ctx.tomorrow)
    clean_str = (
        f"{soiling['cleanliness_pct']:.1f}% Estimated Cleanliness "
        f"({soiling['loss_pct']:.1f}% Estimated Soiling Loss · {soiling['level']} · modeled from AOD proxy)"
    )
    a, b = st.columns(2)
    with a:
        with st.container(key="card_station"):
            card_title("Virtual PV Plant Specifications (Simulation Assumptions)")
            st.markdown(f"""
| Parameter | Specification |
|---|---|
| City / Station | {sc.STATION['name']} |
| Plant Type | **Virtual / Simulated PV Plant** (not connected to a physical plant or SCADA meters) |
| Location | {sc.STATION['lat']}° N, {sc.STATION['lon']}° E · {sc.STATION['altitude_m']} m |
| Rated Capacity | {ctx.cap:,.0f} kWp (virtual simulation capacity) |
| Tilt / Azimuth | {sc.STATION['tilt']} / {sc.STATION['azimuth']} |
| System Losses | {sc.STATION['system_loss']} |
| Estimated Panel Cleanliness | {clean_str} |
| Temp. Coefficient | {sc.STATION['gamma']} |
""")
    with b:
        with st.container(key="card_model"):
            card_title("Forecasting Model & Out-of-Sample Evaluation")
            reg = m.get("accuracy_by_regime") or {}
            reg_row = ""
            if reg and all(k in reg for k in ("clear", "partly_cloudy", "cloudy")):
                reg_row = (
                    f"\n| Accuracy by Sky Regime | Clear {reg['clear']['accuracy_pct']:.2f}% · "
                    f"Partly Cloudy {reg['partly_cloudy']['accuracy_pct']:.2f}% · "
                    f"Cloudy {reg['cloudy']['accuracy_pct']:.2f}% |"
                )
            st.markdown(f"""
| Metric / Property | Value |
|---|---|
| Algorithm | XGBoost Regressor |
| Trained at | {m['trained_at'].replace('T', ' ')} |
| Training dataset | Full 2 years ({m['train_start'][:10]} → {m['train_end'][:10]}) |
| Forecast & Verification Horizon | Tomorrow's Forecast (Day-Ahead) · Sequential log (max 365 days) |
| Annual 24h Day-Ahead Accuracy / MAPE | {fmt_acc(ctx.backtest)['accuracy']} / {fmt_acc(ctx.backtest)['mape']} |{reg_row}
| Day-Ahead MAE / RMSE / R² | {fmt_acc(ctx.backtest)['mae']} / {fmt_acc(ctx.backtest)['rmse']} · R² {fmt_acc(ctx.backtest)['r2']} |
| Model Input Features | {', '.join(m['features'])} |
""")
            if "retrain_msg" in st.session_state:
                st.success(st.session_state.pop("retrain_msg"))
            if st.button("Retrain model", icon=":material/refresh:", key="btn_retrain_model", width="stretch"):
                with st.spinner("Retraining XGBoost model on full 2024–2025 dataset..."):
                    t0 = time.time()
                    model_new, meta_new = sc.retrain_model()
                    clim = get_clear_sky_clim()
                    d_cur = pd.Timestamp("2026-10-19")
                    while d_cur <= ctx.today:
                        sc.seed_past_sample(model_new, meta_new["features"], d_cur, clim=clim, force=True, forecast_only=(d_cur > ctx.today))
                        d_cur += pd.Timedelta(days=1)
                    st.session_state.pop("fc_day", None)
                    st.session_state.pop("fc_base", None)
                    st.session_state.pop("fc_result", None)
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    elapsed = time.time() - t0
                    m_ret = meta_new["metrics"]
                    st.session_state["retrain_msg"] = (
                        f"Model retrained on 2024–2025 in {elapsed:.2f}s! · "
                        f"Expected 24h Accuracy: {m_ret['accuracy_pct']:.2f}% · R²: {m_ret['r2']:.4f} · "
                        f"MAE: {m_ret['mae_kw']:.2f} kW · RMSE: {m_ret['rmse_kw']:.2f} kW"
                    )
                    st.rerun()

    with st.container(key="card_sources"):
        card_title("Data Sources & System Components")
        st.markdown(f"""
| Data Type | Source |
|---|---|
| Historical Weather Data (Training, 2024–2025) | **NASA POWER API** (hourly `ALLSKY_SFC_SW_DWN`, `CLRSKY_SFC_SW_DWN`, `T2M`, `RH2M`, `WS2M`, `CLOUD_AMT`, `AOD_55`) |
| Day-Ahead Weather Forecast (Tomorrow) | **Open-Meteo Weather API** (`shortwave_radiation`, `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m` scaled to 2 m, `cloud_cover`, `precipitation_probability`) |
| Atmospheric Aerosols & Dust Proxy | **Open-Meteo Air Quality API** (CAMS `aerosol_optical_depth` at 550 nm — airborne proxy, not direct panel dust measurement) |
| Observed / Historical Weather for Verification | **Open-Meteo Forecast Analysis & Previous-Runs API** (with NASA POWER dataset fallback) |
| Solar PV Production Data | **Simulated PV Production** (`pvlib` physical PVWatts/Hay-Davies/SAPM model for a virtual {ctx.cap:,.0f} kWp plant — not physically measured) |
| Forecasting Model | **XGBoost Regressor** |
""")
        render_openmeteo_notes()

    with st.container(key="card_notes"):
        card_title("Evaluation Methodology & Limitations")
        st.markdown(f"""
- **Virtual Plant Disclosure:** Because this application is not connected to a live solar farm, the {ctx.cap:,.0f} kWp plant and its hourly reference outputs represent **Simulated PV Production** computed via `pvlib` physical equations from observed weather.
- **Training & Out-of-Sample Validation:** Validation metrics are computed strictly out-of-sample by training on 2024 NASA POWER data and evaluating on 2025 archived Open-Meteo Day-Ahead forecasts against 2025 simulated PV output. The deployed production model is trained on the full 2024–2025 dataset (17,544 hourly records).
- **Accuracy & Non-Zero MAPE Rules:**
  - `Accuracy (%) = max(0, 100 × (1 − Σ|P_sim − P_fc| / max(ΣP_sim, ΣP_fc)))` evaluated strictly on active daylight hours (`P_sim > 0` or `P_fc > 0`).
  - `MAPE (%) = mean(|P_sim − P_fc| / P_sim) × 100%` evaluated strictly on valid non-zero daytime hours where `P_sim ≥ 5%` of rated capacity (`≥ {0.05 * ctx.cap:.0f} kW`) to avoid dawn/dusk division-by-zero distortion.
- **Weather-Corrected Verification:** During Verification and Reporting, the XGBoost model is re-evaluated on observed hourly weather (`Weather-Corrected Forecast`) to distinguish **Weather Forecast Error** (`Forecast − Weather-Corrected`) from **Residual Performance Difference** (`Weather-Corrected − Simulated PV`). Significant unexplained shortfalls are flagged as **Possible Underperformance** for field inspection rather than confirming hardware faults automatically.
- **Estimated Soiling & AOD Limitation:** Atmospheric Aerosol Optical Depth (AOD at 550 nm) measures airborne particulate attenuation, not direct dust deposition on PV glass. Therefore, panel cleanliness and soiling losses are reported as **Estimated Panel Cleanliness** and **Estimated Soiling Loss**, and reset only when a **Panel Cleaning** operation is confirmed (not General Maintenance).
""")
    if st.button("Sign out", key="signout"):
        st.session_state["auth"] = False
        st.rerun()


# ------------------------------------------------------------------ Router
NAV = [("Dashboard", ":material/dashboard:", page_dashboard), ("Forecast", ":material/wb_sunny:", page_forecast),
       ("Verification", ":material/verified:", page_verification), ("Alerts", ":material/notifications:", page_alerts),
       ("Reports", ":material/description:", page_reports), ("Settings", ":material/settings:", page_settings)]


def main():
    if not (st.session_state.get("auth") or DEV_SKIP_LOGIN):
        page_login()
        return
    ctx = context()
    nav_map = dict((n, f) for n, _, f in NAV)
    page = st.session_state.get("page", "Dashboard")
    if page not in nav_map:
        page = "Dashboard"
        st.session_state["page"] = page
    with st.sidebar:
        st.markdown(
            f'<div style="text-align:center;padding:.6rem 0 1.2rem 0"><div style="font-size:2.6rem;color:#C9700F">☀</div>'
            f'<div style="color:{BLUE};font-weight:700;font-size:1.1rem">SolarForecast</div></div>',
            unsafe_allow_html=True)
        for name, icon, _ in NAV:
            if st.button(name, icon=icon, key=f"nav_{name}", width="stretch",
                         type="primary" if name == page else "secondary"):
                st.session_state["page"] = name
                st.rerun()
    nav_map[page](ctx)


main()
