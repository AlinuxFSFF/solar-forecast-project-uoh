import os
import sys
import pandas as pd
from data_processor import SolarDataProcessor, download_nasa, FEATURES, TARGET

# ---------------- Settings ----------------
CLEAN_FILE = "solar_cleaned.csv"         # Preprocessed two-year dataset (Riyadh local time)
RAW_DATASET_FILE = "nasa_solar_dataset.csv"
START_YEAR, END_YEAR = 2024, 2025        # Years to fetch from NASA POWER

LAT, LON, ALTITUDE = 24.7206, 46.7056, 614   # Riyadh (NASA POWER location / MERRA-2 elevation)

# PV plant assumptions (used to compute PV Output from NASA data)
PEAK_POWER_KW = 1000                     # Reference PV system capacity kWp (city benchmark, adjust it)
TILT, AZIMUTH = 25, 180                  # Tilt angle, Azimuth (180 = facing South)
ALBEDO = 0.25                            # Ground reflectance (desert sand)
GAMMA_PDC = -0.0035                      # Power temperature coefficient (1/C), crystalline silicon
SYSTEM_LOSS = 0.14                       # Wiring/soiling/mismatch losses (fraction)

# ---------------- Load or Build Dataset ----------------
if os.path.exists(CLEAN_FILE):
    df = pd.read_csv(CLEAN_FILE, parse_dates=["Datetime"], index_col="Datetime")
    X, y = df[FEATURES].copy(), df[TARGET].copy()
else:
    raw_nasa_file = "nasa_riyadh_hourly.csv"
    if not os.path.exists(raw_nasa_file):
        print(f"Downloading NASA hourly data {START_YEAR}-{END_YEAR}...")
        download_nasa(raw_nasa_file, LAT, LON, START_YEAR, END_YEAR)

    processor = SolarDataProcessor(
        raw_nasa_file, LAT, LON, altitude=ALTITUDE,
        peak_power_kw=PEAK_POWER_KW, tilt=TILT, azimuth=AZIMUTH, albedo=ALBEDO,
        gamma_pdc=GAMMA_PDC, system_loss=SYSTEM_LOSS)
    processor.load_nasa()
    processor.build_dataset()
    processor.save_dataset(RAW_DATASET_FILE)
    processor.preprocess(CLEAN_FILE)
    X, y = processor.get_xy()

# ===== Phase 3: Inputs & Output =====
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.expand_frame_repr', False)

# ===== Show results for a date chosen by the user (YYYY-MM-DD) =====
# Usage:  python main.py 2025-07-15     or just  python main.py  (you will be asked for the date)
hours_per_day = X.groupby(X.index.normalize()).size()
first_day, last_day = hours_per_day.index.min(), hours_per_day[hours_per_day == 24].index.max()
print(f"\nAvailable dates: {first_day:%Y-%m-%d} -> {last_day:%Y-%m-%d} (Riyadh local time)")


def parse_date(text):
    try:
        d = pd.Timestamp(text.strip())
    except (ValueError, TypeError):
        return None
    return d if first_day <= d <= last_day else None


chosen = parse_date(sys.argv[1]) if len(sys.argv) > 1 else None
if len(sys.argv) > 1 and chosen is None:
    print(f"Invalid or out-of-range date '{sys.argv[1]}'.")
while chosen is None:
    try:
        text = input("Enter date (YYYY-MM-DD), e.g. 2025-07-15: ")
    except EOFError:                                  # Non-interactive run: fall back to last full day
        chosen = last_day
        break
    chosen = parse_date(text)
    if chosen is None:
        print(f"Invalid or out-of-range date. Use format YYYY-MM-DD between {first_day:%Y-%m-%d} and {last_day:%Y-%m-%d}.")

day = X.loc[str(chosen.date())].copy()
day[TARGET] = y.loc[str(chosen.date())]
day.index = day.index.strftime("%H:%M")
day.index.name = "Time"
print(f"\n=== Results for {chosen:%A %Y-%m-%d} ===")
print(day.drop(columns=["Hour", "Day of Year"]).round(2).to_string())
print(f"\nTotal energy produced: {day[TARGET].sum():.1f} kWh | Peak power: {day[TARGET].max():.1f} kW "
      f"at {day[TARGET].idxmax()}")
