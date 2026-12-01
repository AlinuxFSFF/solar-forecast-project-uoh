import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import solar_core as sc
import forecast_weather as fw

# ---------------- 1. Load Full 2-Year Dataset (2024–2025) & Train Model ----------------
print("Loading cleaned 2-year NASA dataset (2024–2025)...")
df = sc.load_dataset()
print(f"Full Training Dataset: {df.shape} | {df.index.min():%d-%b-%Y} -> {df.index.max():%d-%b-%Y}")

print("\nTraining XGBoost model on full 2024–2025 dataset (with Day-Ahead validation)...")
model, meta = sc.retrain_model(df)
m = meta["metrics"]
print("Model training completed successfully!")
print(f"Realistic Day-Ahead Accuracy : {m['accuracy_pct']:.2f} %")
print(f"Day-Ahead MAE                : {m['mae_kw']:.2f} kW")
print(f"Day-Ahead RMSE               : {m['rmse_kw']:.2f} kW")
print(f"Day-Ahead MAPE               : {m['mape_pct']:.2f} %")
print(f"Day-Ahead R2                 : {m['r2']:.4f}")
print("Model saved to 'model/solar_xgb.json' and 'model/model_meta.json'")


# ---------------- 2. Plot Helper ----------------
def plot_period(actual, pred, title, path):
    fig, ax = plt.subplots(figsize=(15, 6))
    if actual is not None:
        ax.fill_between(actual.index, actual.values, color="tab:blue", alpha=0.12)
        ax.plot(actual.index, actual.values, color="tab:blue", lw=2.2, label="Actual / Reference PV Output (kW)")
    ax.plot(pred.index, pred.values, color="tab:red", lw=2.0, ls="--", label="Forecasted PV Output (kW)")

    n_days = (pred.index.max().normalize() - pred.index.min().normalize()).days + 1
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d-%b-%Y"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=range(0, 24, 3 if n_days > 1 else 1)))
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", which="minor", labelsize=8, rotation=90, labelcolor="dimgray")
    ax.tick_params(axis="x", which="major", labelsize=11, pad=38)
    ax.grid(True, which="minor", axis="x", color="lightgray", lw=0.5)
    ax.grid(True, which="major", axis="x", color="black", lw=1.2)
    ax.grid(True, axis="y", color="lightgray", lw=0.7)

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Date and hour (Munich local time, Europe/Berlin)", fontsize=12)
    ax.set_ylabel("PV Power (kW)", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=11, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved '{path}'")
    return fig


# ---------------- 3. Live 24-Hour Day-Ahead Verification & Tomorrow's Forecast ----------------
clim = fw.clear_sky_climatology(df)
today = pd.Timestamp.now(tz=fw.TZ).tz_localize(None).normalize()
tomorrow = today + pd.Timedelta(days=1)

# Seed Oct 19 (completed day < today -> 24h Forecast + Actual) and Oct 20 (today -> 24h Forecast + Live Actual up to current hour)
d_oct19 = pd.Timestamp("2026-10-19")
sc.seed_past_sample(model, meta["features"], d_oct19, clim=clim, force=True, forecast_only=(d_oct19 > today))
if today >= pd.Timestamp("2026-10-20"):
    d_oct20 = pd.Timestamp("2026-10-20")
    sc.seed_past_sample(model, meta["features"], d_oct20, clim=clim, force=True, forecast_only=(d_oct20 > today))
verified, _ = sc.sync_verification_log(today, clim=clim, full_df=df)

completed_dates = [d for d, e in sorted(verified.items()) if e.get("actual_kw") is not None]
if completed_dates:
    v_date = completed_dates[-1]
    e = verified[v_date]
    idx_v = pd.date_range(v_date, periods=24, freq="h", name="Datetime")
    fpred_v = pd.Series(np.asarray(e["forecast_kw"], dtype=float), index=idx_v)
    factual_v = pd.Series(np.asarray(e["actual_kw"], dtype=float), index=idx_v)
    mv = sc.metrics(factual_v, fpred_v, 1000)
    print(f"\n--- 24-Hour Day-Ahead Verification ({v_date}, issued {e['issued_date']}) ---")
    print(f"24h Accuracy : {mv['accuracy']:.2f} %")
    print(f"24h MAE      : {mv['mae']:.2f} kW")
    print(f"24h RMSE     : {mv['rmse']:.2f} kW")
    print(f"24h MAPE     : {mv['mape']:.2f} %")
    plot_period(factual_v, fpred_v, f"24-Hour Verification | {pd.Timestamp(v_date):%A %d-%b-%Y}",
                "prediction_vs_reference.png")

try:
    fx, info = fw.fetch_tomorrow(clim=clim, today=today)
except Exception:
    fx = sc.climatology_day(df, tomorrow)
fpred = sc.predict(model, fx, meta["features"])
sc.record_day_ahead_forecast(today, tomorrow, fx, fpred)

ratio = fx["Irradiance"] / fx["Clear Sky Irradiance"].replace(0, np.nan)
cond = np.select([fx["Irradiance"] == 0, ratio >= 0.75, ratio >= 0.4], ["Night", "Sunny", "PartlyCloudy"], "Cloudy")

day_ahead_output = pd.DataFrame({
    "Date": fx.index.strftime("%Y-%m-%d"),
    "Time": fx.index.strftime("%H:00"),
    "Weather": cond,
    "ForecastPVPower(kW)": fpred.values,
    "ForecastIrradiance(W/m2)": fx["Irradiance"].values,
    "ForecastTemp(C)": fx["Temperature"].values,
})
print(f"\n--- Tomorrow's 24-Hour Day-Ahead Forecast ({tomorrow:%Y-%m-%d}) ---")
print(day_ahead_output.to_string(index=False))
print(f"\nForecasted daily energy for {tomorrow:%Y-%m-%d}: {fpred.sum():.2f} kWh | Peak power: {fpred.max():.2f} kW")

day_ahead_output.to_csv("day_ahead_forecast_output.csv", index=False)
print("Forecast saved to 'day_ahead_forecast_output.csv'")
plot_period(None, fpred, f"Day-Ahead Forecast (Next 24 Hours) | {tomorrow:%A %d-%b-%Y}", "day_ahead_forecast.png")
