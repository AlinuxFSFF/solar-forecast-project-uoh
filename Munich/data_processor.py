"""
NASA POWER only pipeline (no PVGIS).

Phase 1: Data Preparation (NASA POWER hourly -> weather + solar irradiance, PV Output computed physically)
Phase 2: Preprocessing    (Missing -> Incorrect -> Date/Time -> Feature Preparation -> solar_cleaned.csv)
Phase 3: Inputs & Output  (X = NASA weather/irradiance + time features, y = PV Output in kW)

NOTE: NASA POWER does not provide PV plant output. The target `PV Output` is therefore computed
from NASA irradiance + temperature + wind using standard, documented equations (pvlib):
  1. Solar position (NREL SPA) at mid-hour.
  2. GHI -> DNI/DHI decomposition (Erbs model).
  3. Transposition to the tilted plane (Hay-Davies model, ground albedo).
  4. Incidence-angle loss on beam component (ASHRAE model).
  5. Cell temperature (SAPM, open-rack glass/glass), wind converted from 2 m to 10 m (power law).
  6. DC power (PVWatts: P = Pdc0 * G/1000 * (1 + gamma * (Tcell - 25))), system losses, inverter (PVWatts AC).
"""
import io
import time
import urllib.request
import numpy as np
import pandas as pd
import pvlib

# ------------------------------------------------------------------ Constants
LOCAL_TZ = "Europe/Berlin"     # Munich local time (CET/CEST)
HOUR_CENTER_MINUTES = 30       # NASA hourly value labelled H covers [H:00, H+1:00): sun position taken at mid-hour
                               # (verified: correlation of NASA clear-sky irradiance with cos(zenith) peaks at +30 min)

NASA_PARAMS = [
    "ALLSKY_SFC_SW_DWN",   # All-sky surface shortwave downward irradiance (GHI)  [Wh/m2 per hour = W/m2 mean]
    "CLRSKY_SFC_SW_DWN",   # Clear-sky surface shortwave downward irradiance      [Wh/m2 per hour]
    "T2M",                 # Temperature at 2 m [C]
    "RH2M",                # Relative humidity at 2 m [%]
    "WS2M",                # Wind speed at 2 m [m/s]
    "CLOUD_AMT",           # Cloud amount [%]
    "AOD_55",              # Aerosol optical depth at 550 nm (dust proxy) [-]
]

FEATURES = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover",
            "Wind Speed", "Dust", "Hour", "Day of Year"]
TARGET = "PV Output"           # kW (Power, not Energy)
DATASET_COLUMNS = ["Irradiance", "Clear Sky Irradiance", "Temperature", "Humidity", "Cloud Cover",
                   "Wind Speed", "Dust", "PV Output"]


# ------------------------------------------------------------------ NASA download
def _parse_nasa_text(text):
    """Parses NASA POWER CSV text (header block + table) into a DataFrame."""
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if l.lstrip("\ufeff").strip().upper().startswith("YEAR,")), None)
    if start is None:
        preview = "\n".join(f"  {i + 1}: {l[:120]!r}" for i, l in enumerate(lines[:15]))
        raise ValueError(f"No data table (YEAR,MO,DY,HR,...) found in NASA response. First lines:\n{preview}")
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = df.columns.astype(str).str.strip().str.upper()
    return df


def download_nasa(path, lat, lon, start_year, end_year, retries=3):
    """Downloads hourly NASA POWER data year by year (UTC) and saves one clean CSV."""
    frames = []
    for year in range(start_year, end_year + 1):
        url = (
            "https://power.larc.nasa.gov/api/temporal/hourly/point?"
            f"parameters={','.join(NASA_PARAMS)}&community=RE&longitude={lon}&latitude={lat}"
            f"&start={year}0101&end={year}1231&format=CSV&time-standard=UTC"
        )
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading NASA POWER {year} (attempt {attempt})...")
                with urllib.request.urlopen(url, timeout=300) as resp:
                    frames.append(_parse_nasa_text(resp.read().decode("utf-8")))
                break
            except Exception as e:
                if attempt == retries:
                    raise RuntimeError(f"Failed to download NASA data for {year}: {e}") from e
                time.sleep(5 * attempt)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    print(f"NASA file saved to {path}")


# ------------------------------------------------------------------ Processor
class SolarDataProcessor:
    NASA_RENAME = {
        "ALLSKY_SFC_SW_DWN": "Irradiance",
        "CLRSKY_SFC_SW_DWN": "Clear Sky Irradiance",
        "T2M": "Temperature",
        "RH2M": "Humidity",
        "WS2M": "Wind Speed",
        "CLOUD_AMT": "Cloud Cover",
        "AOD_55": "Dust",
    }
    MISSING_VALUE = -999

    def __init__(self, nasa_path, lat, lon, altitude=0.0,
                 peak_power_kw=1000.0, tilt=25.0, azimuth=180.0, albedo=0.25,
                 gamma_pdc=-0.0035, system_loss=0.14, encoding="utf-8-sig"):
        """azimuth: 180 = facing south (pvlib convention). gamma_pdc: power temperature coefficient (1/C)."""
        self.nasa_path = nasa_path
        self.lat, self.lon, self.altitude = lat, lon, altitude
        self.peak_power_kw = peak_power_kw
        self.tilt, self.azimuth, self.albedo = tilt, azimuth, albedo
        self.gamma_pdc, self.system_loss = gamma_pdc, system_loss
        self.encoding = encoding
        self.nasa = None
        self.df = None          # Dataset (Munich time)

    # ============ Phase 1: Data Preparation ============
    def load_nasa(self):
        with open(self.nasa_path, encoding=self.encoding, errors="replace") as f:
            text = f.read()
        if "LST" in text[:2000].upper() and "UTC" not in text[:2000].upper():
            raise ValueError("NASA file is in LST. Re-download with time-standard=UTC (use download_nasa).")
        df = _parse_nasa_text(text)

        required = ["YEAR", "MO", "DY", "HR", *self.NASA_RENAME]
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns in NASA file: {missing_cols}\nAvailable: {list(df.columns)}\n"
                             f"Delete {self.nasa_path} to re-download with: {NASA_PARAMS}")
        df = df.replace(self.MISSING_VALUE, np.nan)

        t = pd.to_datetime({"year": df["YEAR"], "month": df["MO"], "day": df["DY"], "hour": df["HR"]},
                           errors="coerce")
        df["UTC"] = t
        df = df.dropna(subset=["UTC"]).drop_duplicates("UTC").set_index("UTC").sort_index()
        df = df[list(self.NASA_RENAME)].rename(columns=self.NASA_RENAME)
        self.nasa = df.apply(pd.to_numeric, errors="coerce")
        print(f"NASA : {len(df)} hours | {df.index.min()} -> {df.index.max()} (UTC)")
        return self.nasa

    def compute_pv_output(self, utc_index, ghi, temp_air, wind_2m, dust=None):
        """Physical PV power model. Returns PV output in kW (same index)."""
        times = utc_index.tz_localize("UTC") + pd.Timedelta(minutes=HOUR_CENTER_MINUTES)
        loc = pvlib.location.Location(self.lat, self.lon, altitude=self.altitude)
        solpos = loc.get_solarposition(times)
        ghi = pd.Series(np.asarray(ghi, dtype=float), index=times)
        temp_air = pd.Series(np.asarray(temp_air, dtype=float), index=times)
        wind_10m = pd.Series(np.asarray(wind_2m, dtype=float), index=times) * (10.0 / 2.0) ** 0.143

        dni_extra = pvlib.irradiance.get_extra_radiation(times)
        er = pvlib.irradiance.erbs(ghi, solpos["zenith"], times)
        dni, dhi = er["dni"].fillna(0), er["dhi"].fillna(0)

        poa = pvlib.irradiance.get_total_irradiance(
            self.tilt, self.azimuth, solpos["apparent_zenith"], solpos["azimuth"],
            dni, ghi, dhi, dni_extra=dni_extra, albedo=self.albedo, model="haydavies")
        aoi = pvlib.irradiance.aoi(self.tilt, self.azimuth, solpos["apparent_zenith"], solpos["azimuth"])
        iam = pvlib.iam.ashrae(aoi, b=0.05)
        poa_eff = (poa["poa_direct"] * iam + poa["poa_diffuse"]).clip(lower=0).fillna(0)
        poa_cell = poa["poa_global"].clip(lower=0).fillna(0)
        if dust is not None:
            # NASA ALLSKY_SFC_SW_DWN already includes atmospheric column aerosol extinction;
            # this factor represents dynamic dust deposition (soiling) on the module glass surface.
            aod = pd.Series(np.asarray(dust, dtype=float), index=times).fillna(0).clip(lower=0)
            soiling_factor = np.exp(-0.04 * aod)
            poa_eff = poa_eff * soiling_factor
            poa_cell = poa_cell * soiling_factor

        t_cell = pvlib.temperature.sapm_cell(
            poa_cell, temp_air, wind_10m,
            **pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"])
        pdc = pvlib.pvsystem.pvwatts_dc(poa_eff, t_cell, self.peak_power_kw, self.gamma_pdc, temp_ref=25.0)
        pdc = pdc * (1.0 - self.system_loss)
        pac = pvlib.inverter.pvwatts(pdc, self.peak_power_kw)
        return pd.Series(np.asarray(pac.clip(lower=0).fillna(0)), index=utc_index).round(3)

    def build_dataset(self):
        """Computes PV Output from NASA data, then converts to Munich local standard time."""
        if self.nasa is None:
            self.load_nasa()
        df = self.nasa.copy()
        valid = df["Irradiance"].notna() & df["Temperature"].notna() & df["Wind Speed"].notna()
        df["PV Output"] = np.nan
        df.loc[valid, "PV Output"] = self.compute_pv_output(
            df.index[valid], df.loc[valid, "Irradiance"], df.loc[valid, "Temperature"],
            df.loc[valid, "Wind Speed"], dust=df.loc[valid, "Dust"]
        ).values
        start_day = df.index.min().normalize()
        end_day = df.index.max().normalize()
        df.index = df.index.tz_localize("UTC").tz_convert(LOCAL_TZ).tz_localize(None)
        df = df[~df.index.duplicated(keep="first")].sort_index()
        full_idx = pd.date_range(start_day, end_day + pd.Timedelta(hours=23), freq="h")
        df = df.reindex(full_idx).interpolate(method="time", limit=2).ffill().bfill()
        df.index.name = "Datetime"
        self.df = df[DATASET_COLUMNS]
        print(f"Dataset: {len(self.df)} hours (Munich time) | PV Output computed from NASA data (pvlib)")
        return self.df

    def save_dataset(self, filename="nasa_solar_dataset.csv"):
        out = self.df[DATASET_COLUMNS].copy()
        out.insert(0, "Hour", out.index.strftime("%H:%M"))
        out.insert(0, "Date", out.index.strftime("%m/%d/%Y"))
        out.to_csv(filename, index=False, encoding="utf-8-sig")
        print(f"Phase 1 ✔  Empty cells: {int(self.df.isna().sum().sum())} | {filename}")

    # ============ Phase 2: Preprocessing ============
    def handle_missing_values(self):
        # Do not fill irradiance or target (do not invent values)
        before = len(self.df)
        self.df = self.df.dropna(subset=["Irradiance", "PV Output"]).copy()
        dropped = before - len(self.df)

        others = [c for c in DATASET_COLUMNS if c not in ("Irradiance", "PV Output")]
        n_missing = int(self.df[others].isna().sum().sum())
        self.df[others] = (
            self.df[others]
            .interpolate(method="time", limit=6, limit_direction="both")
            .ffill().bfill()
        )
        print(f"Missing Values: Dropped {dropped} rows (no irradiance/output), processed {n_missing} other values")
        return self.df

    def fix_incorrect_values(self):
        d = self.df
        neg = int((d["Irradiance"] < 0).sum() + (d["Clear Sky Irradiance"] < 0).sum() + (d["PV Output"] < 0).sum())
        d["Irradiance"] = d["Irradiance"].clip(lower=0)
        d["Clear Sky Irradiance"] = d["Clear Sky Irradiance"].clip(lower=0)
        d["PV Output"] = d["PV Output"].clip(lower=0)
        d["Humidity"] = d["Humidity"].clip(0, 100)
        d["Cloud Cover"] = d["Cloud Cover"].clip(0, 100)
        d["Wind Speed"] = d["Wind Speed"].clip(lower=0)
        d["Dust"] = d["Dust"].clip(lower=0)
        print(f"Incorrect Values: Corrected {neg} negative values (irradiance/output)")
        return self.df

    def validate_no_empty(self):
        """Prevents continuation if any of the columns is empty or contains missing values."""
        if self.df is None or self.df.empty:
            raise ValueError("Dataset is empty after cleaning.")
        empty = self.df[DATASET_COLUMNS].isna().sum()
        if empty.any():
            raise ValueError(f"Empty values found in columns:\n{empty[empty > 0]}")
        print(f"Check ✔  No empty values in any column ({len(self.df)} rows x {len(DATASET_COLUMNS)} columns)")

    def prepare_features(self):
        # Date/Time Processing -> Feature Preparation
        self.df = self.df.sort_index()
        self.df["Hour"] = self.df.index.hour
        self.df["Day of Year"] = self.df.index.dayofyear
        return self.df

    def save_cleaned(self, filename="solar_cleaned.csv"):
        cols = FEATURES + [TARGET]
        self.df[cols].to_csv(filename, encoding="utf-8-sig")
        print(f"Phase 2 ✔  {filename} ({len(self.df)} rows)")

    def preprocess(self, filename="solar_cleaned.csv"):
        self.handle_missing_values()
        self.fix_incorrect_values()
        self.prepare_features()
        self.validate_no_empty()
        self.save_cleaned(filename)
        return self.df

    # ============ Phase 3: Inputs & Output ============
    def get_xy(self):
        X = self.df[FEATURES]
        y = self.df[TARGET]          # kW
        print(f"Phase 3 ✔  X = {FEATURES}")
        print(f"             y = {TARGET} (kW) | X: {X.shape} | y: {y.shape}")
        return X, y
