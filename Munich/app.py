"""
SolarForecast web app (Streamlit) — run with:  streamlit run app.py
Pages: Login, Dashboard, Forecast, Verification, Alerts, Reports, Settings.
Design follows the supplied High-Fidelity mock-ups (navy sidebar, KPI cards, forecast module).
"""
import hashlib
import hmac
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import solar_core as sc
import forecast_weather as fw
import importlib
importlib.reload(sc)
importlib.reload(fw)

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
.hdr {{ display:flex; justify-content:space-between; align-items:center; }}
.hdr .t {{ font-size:1.25rem; font-weight:700; color:{NAVY}; }}
.hdr .s {{ color:#6B7C99; font-size:.95rem; }}
.card-title {{ font-size:1.05rem; font-weight:700; color:{NAVY}; margin-bottom:.55rem; }}
.alert-item {{ display:flex; gap:.8rem; align-items:flex-start; padding:.65rem 0; border-bottom:1px solid {BORDER}; line-height:1.45; }}
.alert-item:last-child {{ border-bottom:none; }}
.alert-item .ic {{ font-size:1.4rem; }}
.alert-item .tx {{ font-size:.92rem; color:#44556F; }}
.alert-item .tt {{ font-weight:700; }}
.badge {{ display:inline-block; padding:3px 12px; border-radius:12px; font-size:.80rem; font-weight:600; }}
.small {{ color:#6B7C99; font-size:.85rem; }}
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


def rain_cols(date):
    """Rain-alert columns (max probability %, total mm, rain window) for `date`; NaN if the rain forecast is unavailable."""
    s = sc.rain_summary(get_rain_outlook(pd.Timestamp(date).strftime("%Y-%m-%d")))
    return {"Rain Prob %": [s["prob"] if s else np.nan],
            "Rain mm": [s["mm"] if s else np.nan],
            "Rain Window": [s["window"] if s else ""]}


def tomorrow_weather(ctx, force=False):
    """(hourly inputs for tomorrow, source text, live?) — live forecast, or NASA climatology if offline."""
    if force:
        get_tomorrow_weather.clear()
    try:
        X, info = get_tomorrow_weather(str(ctx.today.date()))
        return X, f"Open-Meteo weather forecast for Munich (fetched {info['fetched_at']})", True
    except Exception:
        X = sc.climatology_day(get_full_data(), ctx.tomorrow)
        return X, "Typical weather for this season (NASA climatology) — live forecast unavailable", False


def context():
    full_df = get_full_data()
    model, meta = get_model()
    daily_tbl = sc.daily_params_table(full_df)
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
    thresholds = sc.historical_decision_thresholds(full_df, date=tomorrow)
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
        **(rain_cols(d) if with_rain else {}),
    }, index=[d])


def fmt_acc(m):
    """Exact accuracy and error figures (no integer rounding or approximation symbols)."""
    return {
        "accuracy": f"{m['accuracy']:.2f} %",
        "mae": f"{m['mae']:.2f} kW",
        "rmse": f"{m['rmse']:.2f} kW",
        "r2": f"{m['r2']:.4f}",
        "mape": f"{m['mape']:.2f} %",
    }


def ensure_sequential_log(ctx):
    """Ensures tomorrow's forecast is saved as pending, completed days (< today, e.g. Oct 19)
    have full 24h Forecast + Actual, today (e.g. Oct 20) has 24h Forecast + live Actual up to current hour,
    and tomorrow (e.g. Oct 21) has 24h Forecast only."""
    X_tmw, src_tmw, _ = tomorrow_weather(ctx)
    pred_tmw = sc.predict(ctx.model, X_tmw, ctx.meta["features"])
    pred_tmw = sc.apply_soiling_to_prediction(pred_tmw, ctx.tomorrow)
    sc.record_day_ahead_forecast(ctx.today, ctx.tomorrow, X_tmw, pred_tmw, src_tmw)
    clim = get_clear_sky_clim()
    d_cur = pd.Timestamp("2026-10-19")
    while d_cur <= ctx.today:
        sc.seed_past_sample(ctx.model, ctx.meta["features"], d_cur, clim=clim, forecast_only=(d_cur > ctx.today))
        d_cur += pd.Timedelta(days=1)
    return sc.sync_verification_log(ctx.today, clim=clim, full_df=ctx.full_df)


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


def card_title(text):
    st.markdown(f'<div class="card-title">{text}</div>', unsafe_allow_html=True)


def style_fig(fig, height=380):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13, color="#2B3A55"), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#E3EAF5", linecolor="#9FB2D1", showline=True)
    fig.update_yaxes(gridcolor="#E3EAF5", linecolor="#9FB2D1", showline=True, rangemode="tozero")
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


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


def fig_hourly_compare(index, pred, actual, day, chart_type="Line", entry=None):
    day = pd.Timestamp(day)
    fig = go.Figure()

    act_hover = "%{y:.2f} kW<extra>Actual output</extra>"
    fc_hover = "%{y:.2f} kW<extra>Saved Forecast</extra>"
    act_cd = None
    fc_cd = None

    if entry is not None:
        f_irr = entry.get("forecast_irr") or [0.0] * 24
        f_tmp = entry.get("forecast_temp") or [0.0] * 24
        a_irr = entry.get("actual_irr") or [None] * 24
        a_tmp = entry.get("actual_temp") or [None] * 24
        if actual is not None:
            act_cd = [
                f" (Irr: { float(ai):.0f} W/m² · Temp: {float(at):.1f}°C)"
                if ai is not None and pd.notna(ai) and at is not None and pd.notna(at) else ""
                for ai, at in zip(a_irr, a_tmp)
            ]
            act_hover = "<b>%{y:.2f} kW</b>%{customdata}<extra>Actual output</extra>"
        if pred is not None:
            a_vals = actual.values if actual is not None else [np.nan] * len(pred)
            fc_cd = [
                (f" (Error: {float(p - a):+.2f} kW · Fcst Irr: {float(fi):.0f} W/m² · {float(ft):.1f}°C)"
                 if pd.notna(a) else f" (Fcst Irr: {float(fi):.0f} W/m² · {float(ft):.1f}°C)")
                for p, a, fi, ft in zip(pred.values, a_vals, f_irr, f_tmp)
            ]
            fc_hover = "<b>%{y:.2f} kW</b>%{customdata}<extra>Saved Forecast</extra>"

    if chart_type == "Bar":
        if actual is not None:
            fig.add_trace(go.Bar(x=index, y=actual.values, name="Actual output", marker_color=BLUE,
                                 customdata=act_cd, hovertemplate=act_hover))
        if pred is not None:
            fig.add_trace(go.Bar(x=index, y=pred.values, name="Saved Forecast", marker_color=RED, opacity=0.9,
                                 customdata=fc_cd, hovertemplate=fc_hover))
        fig.update_layout(barmode="group")
    elif chart_type == "Step":
        if actual is not None:
            fig.add_trace(go.Scatter(x=index, y=actual.values, name="Actual output", mode="lines+markers",
                                     line=dict(color=BLUE, width=3, shape="hv"), marker=dict(size=6),
                                     fill="tozeroy", fillcolor="rgba(43,108,196,0.12)",
                                     customdata=act_cd, hovertemplate=act_hover))
        if pred is not None:
            fill_mode = "tozeroy" if actual is None else None
            fill_col = "rgba(192,57,43,0.12)" if actual is None else None
            fig.add_trace(go.Scatter(x=index, y=pred.values, name="Saved Forecast", mode="lines+markers",
                                     line=dict(color=RED, width=3, dash="dash", shape="hv"),
                                     marker=dict(size=6, symbol="diamond"),
                                     fill=fill_mode, fillcolor=fill_col,
                                     customdata=fc_cd, hovertemplate=fc_hover))
    else:
        if actual is not None:
            fig.add_trace(go.Scatter(x=index, y=actual.values, name="Actual output", mode="lines+markers",
                                     line=dict(color=BLUE, width=3), marker=dict(size=6), fill="tozeroy",
                                     fillcolor="rgba(43,108,196,0.15)",
                                     customdata=act_cd, hovertemplate=act_hover))
        if pred is not None:
            fill_mode = "tozeroy" if actual is None else None
            fill_col = "rgba(192,57,43,0.12)" if actual is None else None
            fig.add_trace(go.Scatter(x=index, y=pred.values, name="Saved Forecast", mode="lines+markers",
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
                text=f"Live ({lh:02d}:00)", showarrow=False,
                font=dict(size=11, color=ORANGE),
                bgcolor="rgba(255,255,255,0.9)", bordercolor=ORANGE, borderwidth=1, borderpad=3,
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
        "<b>%{y:.1f} kW</b> &nbsp;<span style='color:#6B7C99'>"
        "(Irr: %{customdata[0]:.0f} W/m² · Temp: %{customdata[1]:.1f}°C · Cloud: %{customdata[2]:.0f}%)</span>"
        "<extra>Forecasted</extra>"
    )
    fig = go.Figure()
    if chart_type == "Line":
        fig.add_trace(go.Scatter(x=labels, y=pred.values, name="Forecasted", mode="lines+markers",
                                 line=dict(color=RED, width=3), marker=dict(size=6),
                                 customdata=cdata, hovertemplate=fc_hover))
    elif chart_type == "Area":
        fig.add_trace(go.Scatter(x=labels, y=pred.values, name="Forecasted", mode="lines+markers",
                                 line=dict(color=RED, width=3, shape="spline"), marker=dict(size=6),
                                 fill="tozeroy", fillcolor="rgba(192,57,43,0.15)",
                                 customdata=cdata, hovertemplate=fc_hover))
    else:
        fig.add_trace(go.Bar(x=labels, y=pred.values, name="Forecasted", marker_color=RED, opacity=0.9,
                             customdata=cdata, hovertemplate=fc_hover))
    if clear is not None:
        fig.add_trace(go.Scatter(
            x=labels, y=clear.values, name="Clear-Sky Potential", mode="lines",
            line=dict(color=GREEN, width=2, dash="dot"),
            visible="legendonly",
            hovertemplate="<b>%{y:.1f} kW</b> (Clear-Sky Max)<extra>Clear-Sky Potential</extra>",
        ))
    if actual is not None:
        fig.add_trace(go.Scatter(x=labels, y=actual.values, name="Actual", mode="lines+markers",
                                 line=dict(color=BLUE, width=2.5, dash="dot"), marker=dict(size=6),
                                 hovertemplate="%{y:.1f} kW<extra>Actual</extra>"))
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
    return {"Peak Hour": f"{win[0]:02d}:00–{win[1]:02d}:00" if win else "—",
            "Peak Power": f"{pred.max():,.2f} kW",
            "Daily Energy": f"{pred.sum():,.2f} kWh"}


def page_dashboard(ctx):
    day = ctx.tomorrow
    with st.container(key="card_head"):
        header("Main Dashboard — Next 24 Hours", f"{sc.STATION['name']} &nbsp;·&nbsp; {fmt_day(day)}")

    X, src, live = tomorrow_weather(ctx)
    feats = ctx.meta["features"]
    pred = sc.predict(ctx.model, X, feats)
    pred = sc.apply_soiling_to_prediction(pred, day)
    sc.record_day_ahead_forecast(ctx.today, day, X, pred, src)
    pred = sc.apply_maintenance_to_prediction(pred, day)
    clear = sc.predict(ctx.model, sc.clear_sky_inputs(X), feats)
    k = forecast_kpis(pred, X)
    tmw_row = forecast_daily_row(X, pred, with_rain=True)
    day_alerts = sc.build_alerts(tmw_row, ctx.dust_thr)
    maint_sched = sc.load_maintenance()
    today_str = ctx.today.strftime("%Y-%m-%d")
    if today_str in maint_sched and not maint_sched[today_str].get("completed", False):
        m_td = maint_sched[today_str]
        note_td = m_td.get("note", "Scheduled preventive maintenance & panel inspection")
        all_td = m_td.get("all_day", True)
        win_td = "Full Day (24h · 00:00–23:59)" if all_td else f"Window {sc.format_maint_window(m_td)}"
        td_row = pd.DataFrame([{
            "Date": ctx.today,
            "Type": f"Scheduled Maintenance (Today {today_str} · {win_td})",
            "Severity": "Warning",
            "Details": f"{note_td} · Active PV system maintenance today ({today_str}, {win_td})",
        }])
        day_alerts = pd.concat([td_row, day_alerts], ignore_index=True)

    m_tmw = maint_sched.get(pd.Timestamp(day).strftime("%Y-%m-%d"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(k["Peak Power"], "Forecast Peak", k["Peak Hour"], "#44556F", BLUE)
    with c2:
        kpi(k["Daily Energy"], "Forecast Energy", "Next 24 hours", "#6B7C99", BLUE)
    with c3:
        op = sc.operational_decision(pred.sum(), ctx.thresholds, maint_info=m_tmw)
        state_card(op["badge"], f'{k["Daily Energy"]} · {op["action"]}',
                   op["color"], "Operational Decision")
    with c4:
        kpi(f"{len(day_alerts)}", "Alerts Tomorrow", day_alerts["Type"].iloc[0] if len(day_alerts) else "None",
            ORANGE if len(day_alerts) else GREEN, ORANGE)

    left, right = st.columns([2.1, 1])
    with left:
        with st.container(key="card_chart"):
            ch_t1, ch_t2 = st.columns([3.2, 1.0], vertical_alignment="center")
            with ch_t1:
                card_title("Next 24-Hour Forecast")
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


def page_forecast(ctx):
    day = ctx.tomorrow
    with st.container(key="card_head"):
        header("Forecast Module — Next 24 Hours",
               f"{sc.STATION['name']} &nbsp;·&nbsp; {fmt_day(day)} &nbsp;·&nbsp; 00:00 – 23:00")

    ranges = sc.seasonal_ranges(ctx.daily_tbl, day)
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
        sc.record_day_ahead_forecast(ctx.today, day, Xs, pred_raw, base_src)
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
        pdf = sc.make_pdf(day, kpis, Xs, pred, clear, None, note)
        st.download_button("Export PDF", pdf, file_name=f"solar_forecast_{day:%Y-%m-%d}.pdf",
                           mime="application/pdf", width="stretch", type="primary", key="pdf_fc")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi(kpis["Peak Hour"], "Peak Hour", top=BLUE)
    with c2:
        kpi(kpis["Peak Power"], "Peak Power", top=BLUE)
    with c3:
        kpi(kpis["Daily Energy"], "Daily Energy", top=BLUE)
    with c4:
        state_card(main_cond, sub_cond, scol)

    show(fig_forecast_module(Xs, pred, None, None, day, chart_type=fc_chart))
    if state == sc.STATE_BAD:
        st.error("**Forced forecast (outside physical Earth bounds):**" + "".join(f"\n- {i}" for i in res["issues"]))
    if res.get("warnings"):
        st.warning(
            "**Climatic & logical consistency advisories (forecast computed with reduced confidence):**"
            + "".join(f"\n- {w}" for w in res["warnings"])
        )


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

    day_col, date_col = st.columns([3.2, 1], vertical_alignment="center")
    with date_col:
        picked = st.date_input(
            "Verification Date",
            value=default_d, min_value=min_d, max_value=max_d, format="YYYY-MM-DD",
            key="ver_seq_date", label_visibility="collapsed"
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
        with st.container(key="card_head"):
            if is_today_live:
                header("24-Hour Forecast Verification",
                       f"Day: <b>{target_day:%Y-%m-%d}</b> &nbsp;·&nbsp; Forecast Issued: <b>{issued_day:%Y-%m-%d}</b> &nbsp;·&nbsp; <b>Live Today (24h Forecast · Actual up to {last_hr:02d}:00)</b>")
            elif has_actual:
                header("24-Hour Forecast Verification",
                       f"Day: <b>{target_day:%Y-%m-%d}</b> &nbsp;·&nbsp; Forecast Issued: <b>{issued_day:%Y-%m-%d}</b> &nbsp;·&nbsp; <b>Completed Day (24h Forecast vs 24h Actual)</b>")
            else:
                header("24-Hour Forecast Verification",
                       f"Day: <b>{target_day:%Y-%m-%d}</b> &nbsp;·&nbsp; Forecast Issued: <b>{issued_day:%Y-%m-%d}</b> &nbsp;·&nbsp; <b>Forecast Only (Upcoming Day — Actual starts live when day begins)</b>")

    idx = pd.date_range(target_day, periods=24, freq="h", name="Datetime")
    pred = pd.Series(np.asarray(entry["forecast_kw"], dtype=float), index=idx)
    f_peak = float(pred.max())
    f_kwh = float(pred.sum())

    if has_actual:
        actual = pd.Series(np.asarray(entry["actual_kw"], dtype=float), index=idx)
        a_valid = actual.dropna()
        a_peak = float(a_valid.max()) if len(a_valid) else 0.0
        a_kwh = float(a_valid.sum()) if len(a_valid) else 0.0
        m = sc.metrics(actual, pred, ctx.cap)
        m_fmt = fmt_acc(m)
        peak_diff = f_peak - a_peak
        f_comp_kwh = float(pred[actual.notna()].sum()) if is_today_live else f_kwh
        energy_diff = f_comp_kwh - a_kwh

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi(m_fmt["accuracy"],
                f"Accuracy (00:00–{last_hr:02d}:00)" if is_today_live else "24-Hour Accuracy",
                f"MAPE {m_fmt['mape']}", "#44556F", GREEN)
        with c2:
            kpi(f"{f_kwh:,.2f} kWh", "24h Forecast Energy",
                f"{energy_diff:+,.2f} kWh vs actual" + (f" (to {last_hr:02d}:00)" if is_today_live else ""),
                GREEN if abs(energy_diff) < 350 else ORANGE, BLUE)
        with c3:
            kpi(f"{f_peak:,.2f} kW", "Forecast Peak", f"{peak_diff:+.2f} kW vs actual",
                GREEN if abs(peak_diff) < 75 else ORANGE, BLUE)
        with c4:
            kpi(m_fmt["mae"],
                f"MAE (00:00–{last_hr:02d}:00)" if is_today_live else "24-Hour MAE",
                f"RMSE {m_fmt['rmse']} · R² {m_fmt['r2']}", "#6B7C99", BLUE)
        with c5:
            kpi(f"{a_kwh:,.2f} kWh",
                f"Actual Energy (to {last_hr:02d}:00)" if is_today_live else "Actual Energy (24h)",
                f"Peak {a_peak:,.2f} kW", "#6B7C99", "#44556F")

        diag = sc.diagnose_deviation(
            actual.values, pred.values,
            entry["actual_irr"], entry["forecast_irr"],
            sc.DEVIATION_ALERT_PCT,
            target_date=target_day,
            entry=entry,
            dust_thr=ctx.dust_thr,
        )
        w_note = diag.get("weather_note", "")
        w_note_html = (
            f'<div style="width:100%;box-sizing:border-box;font-size:.86rem;color:#2B3A55;background:#F2F6FC;'
            f'border:1px solid #D7E3F4;border-radius:4px;padding:.32rem .75rem;margin-top:.5rem;">'
            f'<b style="color:#1C2F5E;">Observed Weather Impact:</b> &nbsp;{w_note}</div>'
            if w_note else ""
        )
        with st.container(key="card_diag"):
            st.markdown(
                f'<div style="border-left:4px solid {diag["color"]};padding:.25rem 0 .25rem .85rem;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.8rem 1.2rem;">'
                f'<div style="flex:1;min-width:320px;">'
                f'<div style="font-size:.84rem;font-weight:700;color:#6B7C99;text-transform:uppercase;letter-spacing:.05em;margin-bottom:.45rem;">'
                f'Post-Day Diagnostic Engine — Weather Error vs. PV Performance</div>'
                f'<div style="font-size:1.16rem;font-weight:700;color:{diag["color"]};line-height:1.35;margin-bottom:.4rem;">'
                f'{diag["icon"]} &nbsp;{diag["status"]} &nbsp;·&nbsp; '
                f'<span style="font-size:.95rem;color:#2B3A55;font-weight:600;">{diag["diagnosis"]}</span></div>'
                f'<div style="font-size:.90rem;color:#44556F;line-height:1.55;">{diag["cause"]} '
                f'<span style="color:#6B7C99;">(Power Dev: <b style="color:#2B3A55;">{diag["power_dev_pct"]:.2f}%</b> · '
                f'Irradiance Dev: <b style="color:#2B3A55;">{diag["weather_err_pct"]:.2f}%</b>)</span></div>'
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
                    card_title(f"24-Hour Hourly Profile — 24h Forecast vs Live Actual up to {last_hr:02d}:00 ({fmt_day(target_day)})")
                else:
                    card_title(f"24-Hour Hourly Profile — Forecast vs Actual ({fmt_day(target_day)})")
            with v_ch2:
                ver_chart = chart_selector("ver_chart_mode", VER_CHART_MODES)
            show(fig_hourly_compare(idx, pred, actual, target_day, chart_type=ver_chart, entry=entry))

        with st.container(key="card_table"):
            t_ch1, t_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with t_ch1:
                if is_today_live:
                    card_title(f"24-Hour Hourly Breakdown — {fmt_day(target_day)} (24h Forecast · Live Actual up to {last_hr:02d}:00)")
                else:
                    card_title(f"24-Hour Hourly Breakdown — {fmt_day(target_day)} (Forecast vs Actual)")
            with t_ch2:
                more_details = st.toggle("More details", value=False, key="ver_more_details")
            tbl_data = {
                "Hour": idx.strftime("%H:00"),
                "Forecast (kW)": pred.values,
                "Actual (kW)": actual.values,
                "Error (kW)": resid.values,
                "Forecast Irradiance (W/m²)": np.asarray(entry["forecast_irr"], dtype=float),
                "Actual Irradiance (W/m²)": np.asarray(entry["actual_irr"], dtype=float),
                "Forecast Temp (°C)": np.asarray(entry["forecast_temp"], dtype=float),
                "Actual Temp (°C)": np.asarray(entry["actual_temp"], dtype=float),
            }
            if more_details:
                tbl_data["Forecast Cloud (%)"] = np.asarray(entry.get("forecast_cloud") or [np.nan] * 24, dtype=float)
                tbl_data["Actual Cloud (%)"] = np.asarray(entry.get("actual_cloud") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Humidity (%)"] = np.asarray(entry.get("forecast_humidity") or [np.nan] * 24, dtype=float)
                tbl_data["Actual Humidity (%)"] = np.asarray(entry.get("actual_humidity") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Wind (m/s)"] = np.asarray(entry.get("forecast_wind") or [np.nan] * 24, dtype=float)
                tbl_data["Actual Wind (m/s)"] = np.asarray(entry.get("actual_wind") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Dust (AOD)"] = np.asarray(entry.get("forecast_dust") or [np.nan] * 24, dtype=float)
                tbl_data["Actual Dust (AOD)"] = np.asarray(entry.get("actual_dust") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Rain Prob (%)"] = np.asarray(entry.get("forecast_rain_prob") or [0.0] * 24, dtype=float)
                tbl_data["Actual Rain (mm)"] = np.asarray(entry.get("actual_rain_mm") or [0.0] * 24, dtype=float)
            tbl = pd.DataFrame(tbl_data)
            st.dataframe(tbl, width="stretch", hide_index=True, height=280)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi(f"{f_kwh:,.2f} kWh", "24h Forecast Energy", f"Issued {issued_day:%Y-%m-%d}", "#44556F", BLUE)
        with c2:
            kpi(f"{f_peak:,.2f} kW", "Forecast Peak", "Day-ahead peak", "#44556F", BLUE)
        with c3:
            kpi("Forecast Only", "Upcoming Day", "Actual starts live when day begins", ORANGE, ORANGE)

        with st.container(key="card_hourly"):
            v_ch1, v_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with v_ch1:
                card_title(f"24-Hour Hourly Profile — Saved Forecast Only ({fmt_day(target_day)})")
            with v_ch2:
                ver_chart = chart_selector("ver_chart_mode", VER_CHART_MODES)
            show(fig_hourly_compare(idx, pred, None, target_day, chart_type=ver_chart, entry=entry))

        with st.container(key="card_table"):
            t_ch1, t_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
            with t_ch1:
                card_title(f"24-Hour Hourly Breakdown — {fmt_day(target_day)} (Forecast Only — Upcoming Day)")
            with t_ch2:
                more_details = st.toggle("More details", value=False, key="ver_more_details")
            tbl_data = {
                "Hour": idx.strftime("%H:00"),
                "Forecast (kW)": pred.values,
                "Forecast Irradiance (W/m²)": np.asarray(entry["forecast_irr"], dtype=float),
                "Forecast Temp (°C)": np.asarray(entry["forecast_temp"], dtype=float),
            }
            if more_details:
                tbl_data["Forecast Cloud (%)"] = np.asarray(entry.get("forecast_cloud") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Humidity (%)"] = np.asarray(entry.get("forecast_humidity") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Wind (m/s)"] = np.asarray(entry.get("forecast_wind") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Dust (AOD)"] = np.asarray(entry.get("forecast_dust") or [np.nan] * 24, dtype=float)
                tbl_data["Forecast Rain Prob (%)"] = np.asarray(entry.get("forecast_rain_prob") or [0.0] * 24, dtype=float)
            tbl = pd.DataFrame(tbl_data)
            st.dataframe(tbl, width="stretch", hide_index=True, height=280)

    with st.container(key="card_seq_log"):
        s_ch1, s_ch2 = st.columns([3.4, 1.0], vertical_alignment="center")
        with s_ch1:
            card_title("Sequential Verification Log")
        with s_ch2:
            seq_more = st.toggle("More details", value=False, key="ver_seq_more_details")
        log_rows = []
        for t_str in ver_dates:
            e = verified[t_str]
            t_ts = pd.Timestamp(e["target_date"])
            p_s = pd.Series(np.asarray(e["forecast_kw"], dtype=float))
            if e.get("actual_kw") is not None:
                a_s = pd.Series(np.asarray(e["actual_kw"], dtype=float))
                a_clean = a_s.dropna()
                em = sc.metrics(a_s, p_s, ctx.cap)
                last_h = int(e.get("last_actual_hour", 23))
                status_str = (
                    f"Live Today (24h Forecast · Actual up to {last_h:02d}:00)"
                    if t_ts == ctx.today
                    else "Completed (24h Forecast vs Actual)"
                )
                if e.get("maintenance_info"):
                    m_inf = e["maintenance_info"]
                    m_w = "24h" if m_inf.get("all_day", True) else sc.format_maint_window(m_inf)
                    m_sym = "✔" if m_inf.get("completed", False) else "🛠"
                    status_str += f" · {m_sym} Maintenance ({m_w})"
                row_item = {
                    "Date": e["target_date"],
                    "Forecast Issued": e["issued_date"],
                    "Status": status_str,
                    "Forecast Energy (kWh)": float(p_s.sum()),
                    "Actual Energy (kWh)": float(a_clean.sum()) if len(a_clean) else np.nan,
                    "Forecast Peak (kW)": float(p_s.max()),
                    "Actual Peak (kW)": float(a_clean.max()) if len(a_clean) else np.nan,
                    "Accuracy (%)": round(float(em["accuracy"]), 2),
                    "MAE (kW)": round(float(em["mae"]), 2),
                    "RMSE (kW)": round(float(em["rmse"]), 2),
                    "MAPE (%)": round(float(em["mape"]), 2),
                    "R²": round(float(em["r2"]), 4),
                }
            else:
                st_f = "Forecast Only (Upcoming Day — Actual starts when day begins)"
                if e.get("maintenance_info"):
                    m_inf = e["maintenance_info"]
                    m_w = "24h" if m_inf.get("all_day", True) else sc.format_maint_window(m_inf)
                    m_sym = "✔" if m_inf.get("completed", False) else "🛠"
                    st_f += f" · {m_sym} Maintenance ({m_w})"
                row_item = {
                    "Date": e["target_date"],
                    "Forecast Issued": e["issued_date"],
                    "Status": st_f,
                    "Forecast Energy (kWh)": float(p_s.sum()),
                    "Actual Energy (kWh)": np.nan,
                    "Forecast Peak (kW)": float(p_s.max()),
                    "Actual Peak (kW)": np.nan,
                    "Accuracy (%)": np.nan,
                    "MAE (kW)": np.nan,
                    "RMSE (kW)": np.nan,
                    "MAPE (%)": np.nan,
                    "R²": np.nan,
                }
            if seq_more:
                fc_cld = np.asarray(e.get("forecast_cloud") or [np.nan] * 24, dtype=float)
                fc_hum = np.asarray(e.get("forecast_humidity") or [np.nan] * 24, dtype=float)
                fc_wnd = np.asarray(e.get("forecast_wind") or [np.nan] * 24, dtype=float)
                fc_dst = np.asarray(e.get("forecast_dust") or [np.nan] * 24, dtype=float)
                fc_rnp = np.asarray(e.get("forecast_rain_prob") or [0.0] * 24, dtype=float)
                row_item["Forecast Cloud (%)"] = float(np.nanmean(fc_cld)) if np.any(~np.isnan(fc_cld)) else np.nan
                row_item["Forecast Humidity (%)"] = float(np.nanmean(fc_hum)) if np.any(~np.isnan(fc_hum)) else np.nan
                row_item["Forecast Wind (m/s)"] = float(np.nanmean(fc_wnd)) if np.any(~np.isnan(fc_wnd)) else np.nan
                row_item["Forecast Dust (AOD)"] = float(np.nanmean(fc_dst)) if np.any(~np.isnan(fc_dst)) else np.nan
                row_item["Forecast Rain Prob (%)"] = float(np.nanmax(fc_rnp)) if np.any(~np.isnan(fc_rnp)) else 0.0
                if e.get("actual_kw") is not None:
                    ac_cld = np.asarray(e.get("actual_cloud") or [np.nan] * 24, dtype=float)
                    ac_hum = np.asarray(e.get("actual_humidity") or [np.nan] * 24, dtype=float)
                    ac_wnd = np.asarray(e.get("actual_wind") or [np.nan] * 24, dtype=float)
                    ac_dst = np.asarray(e.get("actual_dust") or [np.nan] * 24, dtype=float)
                    ac_rnm = np.asarray(e.get("actual_rain_mm") or [0.0] * 24, dtype=float)
                    row_item["Actual Cloud (%)"] = float(np.nanmean(ac_cld)) if np.any(~np.isnan(ac_cld)) else np.nan
                    row_item["Actual Humidity (%)"] = float(np.nanmean(ac_hum)) if np.any(~np.isnan(ac_hum)) else np.nan
                    row_item["Actual Wind (m/s)"] = float(np.nanmean(ac_wnd)) if np.any(~np.isnan(ac_wnd)) else np.nan
                    row_item["Actual Dust (AOD)"] = float(np.nanmean(ac_dst)) if np.any(~np.isnan(ac_dst)) else np.nan
                    row_item["Actual Rain (mm)"] = round(float(np.nansum(ac_rnm)), 2) if np.any(~np.isnan(ac_rnm)) else 0.0
                else:
                    row_item["Actual Cloud (%)"] = np.nan
                    row_item["Actual Humidity (%)"] = np.nan
                    row_item["Actual Wind (m/s)"] = np.nan
                    row_item["Actual Dust (AOD)"] = np.nan
                    row_item["Actual Rain (mm)"] = np.nan
            log_rows.append(row_item)
        st.dataframe(pd.DataFrame(log_rows), width="stretch", hide_index=True)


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
        kpi(f"{soiling_day['cleanliness_pct']:.1f} %", "Panel Cleanliness",
            f"-{soiling_day['loss_pct']:.1f}% dust ({soiling_day['level']})" if soiling_day["loss_pct"] > 0 else "Clean Panels (0.0% dust loss)",
            soil_col, soil_col)
    with c3:
        max_t = float(day_row_df.loc[day, "Max Temp"]) if pd.notna(day_row_df.loc[day, "Max Temp"]) else np.nan
        kpi(f"{max_t:.2f} °C" if pd.notna(max_t) else "—", "Max Temperature",
            f"Heat Alert >= {sc.HEAT_ALERT_C:.0f}°C" if pd.notna(max_t) and max_t >= sc.HEAT_ALERT_C else ("Normal thermal range" if pd.notna(max_t) else "Future date (weather pending)"),
            RED if pd.notna(max_t) and max_t >= sc.HEAT_ALERT_C else GREEN, BLUE)
    with c4:
        dust_val = float(day_row_df.loc[day, "Mean Dust"]) if pd.notna(day_row_df.loc[day, "Mean Dust"]) else np.nan
        kpi(f"{dust_val:.2f}" if pd.notna(dust_val) else "—", "Dust Index (AOD)",
            f"Dust Alert >= {ctx.dust_thr:.2f}" if pd.notna(dust_val) and dust_val >= ctx.dust_thr else ("Normal aerosol level" if pd.notna(dust_val) else "Future date (weather pending)"),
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
                icon = "🛠" if "Maintenance" in a["Type"] else ("⚠" if a["Severity"] == "Warning" else "ℹ")
                st.markdown(f'<div class="alert-item"><span class="ic" style="color:{color}">{icon}</span>'
                            f'<span class="tx"><span class="tt" style="color:{color}">{a["Type"]} ({a["Severity"]})</span><br>'
                            f'{a["Details"]}</span></div>', unsafe_allow_html=True)

    with st.container(key="card_maint"):
        card_title("PV System Maintenance Scheduler")
        r1_d, r1_mode, r1_sh, r1_sm, r1_eh, r1_em = st.columns(
            [1.15, 1.65, 0.65, 0.65, 0.65, 0.65], vertical_alignment="bottom"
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
        default_note = cur_m.get("note", "Scheduled preventive maintenance & panel inspection")
        default_all_day = cur_m.get("all_day", True)
        default_sh = int(cur_m.get("start_hour", 8)) if not default_all_day else 8
        default_sm = int(cur_m.get("start_minute", 0)) if not default_all_day else 0
        default_eh = int(cur_m.get("end_hour", 16)) if not default_all_day else 16
        default_em = int(cur_m.get("end_minute", 0)) if not default_all_day else 0

        hour_opts = list(range(24))
        min_opts = list(range(60))
        with r1_mode:
            maint_scope = st.selectbox(
                "Maintenance Duration",
                options=["Full Day (24 Hours — 00:00–23:59)", "Specific Time Window (Hour & Minute From–To)"],
                index=0 if default_all_day else 1,
                key=f"maint_scope_{maint_str}",
            )
        is_all_day = maint_scope.startswith("Full Day")
        if is_all_day:
            with r1_sh:
                st.selectbox("From Hour", options=[0], format_func=lambda h: f"{h:02d}", disabled=True, key=f"maint_ad_sh_{maint_str}")
            with r1_sm:
                st.selectbox("From Min", options=[0], format_func=lambda m: f"{m:02d}", disabled=True, key=f"maint_ad_sm_{maint_str}")
            with r1_eh:
                st.selectbox("To Hour", options=[23], format_func=lambda h: f"{h:02d}", disabled=True, key=f"maint_ad_eh_{maint_str}")
            with r1_em:
                st.selectbox("To Min", options=[59], format_func=lambda m: f"{m:02d}", disabled=True, key=f"maint_ad_em_{maint_str}")
            start_hr, start_min, end_hr, end_min = 0, 0, 23, 59
        else:
            with r1_sh:
                start_hr = st.selectbox(
                    "From Hour",
                    options=hour_opts,
                    index=default_sh,
                    format_func=lambda h: f"{h:02d}",
                    key=f"maint_sh_{maint_str}",
                )
            with r1_sm:
                start_min = st.selectbox(
                    "From Min",
                    options=min_opts,
                    index=default_sm,
                    format_func=lambda m: f"{m:02d}",
                    key=f"maint_sm_{maint_str}",
                )
            with r1_eh:
                end_hr = st.selectbox(
                    "To Hour",
                    options=hour_opts,
                    index=default_eh,
                    format_func=lambda h: f"{h:02d}",
                    key=f"maint_eh_{maint_str}",
                )
            with r1_em:
                end_min = st.selectbox(
                    "To Min",
                    options=min_opts,
                    index=default_em,
                    format_func=lambda m: f"{m:02d}",
                    key=f"maint_em_{maint_str}",
                )

        r2_note, r2_add = st.columns([3.85, 1.55], vertical_alignment="bottom")
        with r2_note:
            maint_note = st.text_input(
                f"Maintenance note ({maint_str})",
                value=default_note,
                key=f"maint_note_{maint_str}",
            )
        with r2_add:
            if st.button("Schedule Maintenance", type="primary", width="stretch", key="btn_add_maint"):
                sc.add_maintenance_date(
                    maint_ts,
                    maint_note,
                    all_day=is_all_day,
                    start_hour=start_hr,
                    start_minute=start_min,
                    end_hour=end_hr,
                    end_minute=end_min,
                )
                st.session_state["_jump_alr_date"] = maint_picked
                st.rerun()

        if maint_sched:
            st.markdown(
                f'<div style="font-size:.92rem;font-weight:700;color:{NAVY};margin:1rem 0 .45rem 0">'
                f'Scheduled Maintenance Items ({len(maint_sched)})</div>',
                unsafe_allow_html=True,
            )
            for m_date in sorted(maint_sched.keys()):
                m_info = maint_sched[m_date]
                m_ts = pd.Timestamp(m_date)
                m_all = m_info.get("all_day", True)
                m_done = bool(m_info.get("completed", False))
                win_s = sc.format_maint_window(m_info)
                win_txt = "Full Day (24h · 00:00–23:59)" if m_all else f"Window {win_s}"
                if m_done:
                    imp_txt = "Panels Cleaned (Accumulated Dust Reset to 0.0% · System Online)"
                    m_status = "✔ Completed · Panels Cleaned"
                    st_col = GREEN
                    m_icon = "✔"
                else:
                    imp_txt = "0.0 kW (24h System Offline)" if m_all else f"0.0 kW during {win_s}"
                    m_icon = "🛠"
                    if m_ts < ctx.today:
                        m_status = "Past Maintenance"
                        st_col = "#6B7C99"
                    elif m_ts == ctx.today:
                        m_status = "Active Today (Shown on Dashboard)"
                        st_col = ORANGE
                    elif m_ts == ctx.tomorrow:
                        m_status = "Scheduled Tomorrow (Curtailed on Forecast)"
                        st_col = ORANGE
                    else:
                        m_status = "Upcoming Scheduled"
                        st_col = BLUE
                rec_at = m_info.get("created_at", "").replace("T", " ")
                note_txt = m_info.get("note", "")

                show_complete_btn = not m_done
                if show_complete_btn:
                    item_col, cmp_col, rm_col = st.columns([3.65, 0.95, 0.95], vertical_alignment="center")
                else:
                    item_col, rm_col = st.columns([4.6, 0.95], vertical_alignment="center")
                    cmp_col = None

                with item_col:
                    st.markdown(
                        f'<div style="background:{FIELD};border:1px solid {BORDER};border-left:4px solid {st_col};'
                        f'padding:.6rem .9rem;border-radius:2px;margin-bottom:.35rem">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem">'
                        f'<span style="font-weight:700;color:{NAVY};font-size:.96rem">{m_icon} {m_date} &nbsp;·&nbsp; '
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
                        if st.button("Complete", icon=":material/check_circle:", type="primary", width="stretch", key=f"btn_cmp_maint_{m_date}"):
                            sc.complete_maintenance_date(m_date)
                            st.rerun()
                with rm_col:
                    if st.button("Remove", icon=":material/delete:", width="stretch", key=f"btn_rm_maint_{m_date}"):
                        sc.remove_maintenance_date(m_date)
                        for k_pref in ("maint_scope_", "maint_sh_", "maint_sm_", "maint_eh_", "maint_em_", "maint_note_"):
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

    def entry_values(key):
        values = entry.get(key)
        values = list(values) if isinstance(values, (list, tuple, np.ndarray)) else []
        return (values[:24] + [np.nan] * max(0, 24 - len(values)))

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
        clim = get_clear_sky_clim()
        Xday["Clear Sky Irradiance"] = [clim.values[min(ts.dayofyear, 365) - 1, ts.hour] for ts in idx]
        Xday["Rain mm"] = [np.nan] * 24
        pred = pd.Series(np.asarray(entry_values("forecast_kw"), dtype=float), index=idx, name="Forecast (kW)")
        clear = sc.predict(ctx.model, sc.clear_sky_inputs(Xday), ctx.meta["features"])

    actual = None
    actual_inputs = None
    if entry.get("actual_kw") is not None:
        actual = pd.Series(np.asarray(entry_values("actual_kw"), dtype=float), index=idx, name="Actual (kW)")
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

    inputs = current_res["inputs"] if current_res is not None else sc.day_params(Xday)
    issues = current_res.get("issues", []) if current_res is not None else []
    warnings = current_res.get("warnings", []) if current_res is not None else []
    main_cond, sub_cond, _ = sc.describe_day_state(Xday, pred, inputs, issues, warnings)
    kpis = forecast_kpis(pred, Xday)
    kpis["State"] = main_cond
    compare_period = int(actual.notna().sum()) if actual is not None else 0
    summary_note = (f"State: {main_cond} ({sub_cond})" +
                    (f" · Actual reference available for {compare_period} of 24 hours" if actual is not None else " · Actual reference not available yet"))
    note = (summary_note + " · Forecast inputs: " +
            ", ".join(f"{sc.PARAM_SPECS[k][0].split(' (')[0]} = {v}" for k, v in inputs.items()))

    table_data = {
        "Hour": idx.strftime("%H:%M"),
        "Forecast (kW)": pred.values,
        "Actual (kW)": actual.values if actual is not None else [np.nan] * 24,
        "Error (kW)": pred.values - actual.values if actual is not None else [np.nan] * 24,
        "Forecast Irradiance (W/m²)": Xday["Irradiance"].values,
        "Actual Irradiance (W/m²)": actual_inputs["Irradiance"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Temp (°C)": Xday["Temperature"].values,
        "Actual Temp (°C)": actual_inputs["Temperature"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Cloud (%)": Xday["Cloud Cover"].values,
        "Actual Cloud (%)": actual_inputs["Cloud Cover"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Humidity (%)": Xday["Humidity"].values,
        "Actual Humidity (%)": actual_inputs["Humidity"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Wind (m/s)": Xday["Wind Speed"].values,
        "Actual Wind (m/s)": actual_inputs["Wind Speed"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Dust (AOD)": Xday["Dust"].values,
        "Actual Dust (AOD)": actual_inputs["Dust"].values if actual_inputs is not None else [np.nan] * 24,
        "Forecast Rain Prob (%)": Xday["Rain Prob"].values,
        "Actual Rain (mm)": actual_inputs["Rain mm"].values if actual_inputs is not None else [np.nan] * 24,
    }
    table = pd.DataFrame(table_data)
    table.insert(0, "Date", idx.strftime("%Y-%m-%d"))
    table["State"] = f"{main_cond} ({sub_cond})"

    with day_col:
        with st.container(key="card_reports_head"):
            header("Reports")

    with st.container(key="card_report"):
        t_col, tog_col, b1, b2 = st.columns([2.35, 1.25, 0.95, 0.95], vertical_alignment="center")
        with t_col:
            card_title(f"Hourly Report — {fmt_day(day)}")
        with tog_col:
            details = st.toggle("Show weather details", value=False, key="report_details")
        b1.download_button("Download PDF", sc.make_pdf(day, kpis, Xday, pred, clear, actual,
                                                        note if details else summary_note, actual_inputs,
                                                        include_details=details),
                           file_name=f"solar_report_{day:%Y-%m-%d}.pdf", mime="application/pdf",
                           type="primary", width="stretch", key="pdf_rep")
        b2.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"solar_report_{day:%Y-%m-%d}.csv", mime="text/csv", width="stretch")
        default_cols = ["Date", "Hour", "Forecast (kW)", "Actual (kW)", "Error (kW)", "State"]
        extra_cols = [c for c in table.columns if c not in default_cols]
        st.dataframe(table[default_cols + (extra_cols if details else [])], width="stretch", hide_index=True, height=520)


def page_settings(ctx):
    with st.container(key="card_head"):
        header("Settings", "City, PV system, model and data information")
    m = ctx.meta
    soiling = sc.compute_soiling_state(ctx.tomorrow)
    clean_str = (
        f"{soiling['cleanliness_pct']:.1f}% Clean "
        f"({soiling['loss_pct']:.1f}% Accumulated Dust Loss · {soiling['level']})"
    )
    a, b = st.columns(2)
    with a:
        with st.container(key="card_station"):
            card_title("City & PV System (assumptions used to compute PV output)")
            st.markdown(f"""
| | |
|---|---|
| City | {sc.STATION['name']} |
| Location | {sc.STATION['lat']}° N, {sc.STATION['lon']}° E · {sc.STATION['altitude_m']} m |
| Capacity | {ctx.cap:,.0f} kWp |
| Tilt / Azimuth | {sc.STATION['tilt']} / {sc.STATION['azimuth']} |
| System losses | {sc.STATION['system_loss']} |
| Panel cleanliness | {clean_str} |
| Temp. coefficient | {sc.STATION['gamma']} |
| Data source | {sc.STATION['data_source']} |
""")
    with b:
        with st.container(key="card_model"):
            card_title("Forecasting model")
            reg = m.get("accuracy_by_regime") or {}
            reg_row = ""
            if reg and all(k in reg for k in ("clear", "partly_cloudy", "cloudy")):
                reg_row = (
                    f"\n| Accuracy by Sky Regime | Clear {reg['clear']['accuracy_pct']:.2f}% · "
                    f"Partly Cloudy {reg['partly_cloudy']['accuracy_pct']:.2f}% · "
                    f"Cloudy {reg['cloudy']['accuracy_pct']:.2f}% |"
                )
            st.markdown(f"""
| | |
|---|---|
| Algorithm | XGBoost regressor |
| Trained at | {m['trained_at'].replace('T', ' ')} |
| Training dataset | Full 2 years ({m['train_start'][:10]} → {m['train_end'][:10]}) |
| Evaluation & Forecast horizon | Next 24 hours (Day-Ahead) · Sequential verification (max 365 days) |
| Annual 24h Day-Ahead Accuracy / MAPE | {fmt_acc(ctx.backtest)['accuracy']} / {fmt_acc(ctx.backtest)['mape']} |{reg_row}
| Day-Ahead MAE / RMSE / R² | {fmt_acc(ctx.backtest)['mae']} / {fmt_acc(ctx.backtest)['rmse']} · R² {fmt_acc(ctx.backtest)['r2']} |
| Inputs | {', '.join(m['features'])} |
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

    with st.container(key="card_notes"):
        card_title("Method & limitations")
        st.markdown("""
- The model is trained on the **full two-year NASA POWER dataset (2024–2025)** (17,544 hourly records).
- **Forecast & Verification = 24-Hour Day-Ahead Horizon.** Tomorrow's 24-hour inputs are fetched live from Open-Meteo.
- **Sequential Verification Log:** Only dates up to **Today** can be viewed in Verification (tomorrow unlocks only when tomorrow arrives), storing up to a maximum of **1 full year (365 days)**.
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
