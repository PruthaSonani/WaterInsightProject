"""
WaterInsight - shared logic used by the notebooks and the Streamlit dashboard.

Keeping feature engineering, input validation, prediction and anomaly detection in
one module guarantees that training and the dashboard use identical calculations.

Units used throughout the project
---------------------------------
- Water volume: litres (L) and cubic metres (m3); 1 m3 = 1,000 L; 1 US gallon = 3.78541 L
- Temperature: MONTHLY MEAN 2 m air temperature in degrees Celsius
  (average of all hours of the month - not the daily maximum)
- Rainfall: MONTHLY TOTAL precipitation in millimetres
  (NASA POWER daily-average rate x number of days in the month)
- Per-capita target: residential litres per person per day (LPCD)
"""
from __future__ import annotations

import calendar
from pathlib import Path

import numpy as np
import pandas as pd

GALLON_TO_LITRE = 3.78541

# ---------------------------------------------------------------- project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
POWERBI_DIR = PROJECT_ROOT / "powerbi"

CLEANED_PATH = PROCESSED_DIR / "water_consumption_cleaned.csv"
FEATURES_PATH = PROCESSED_DIR / "water_consumption_features.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"

RAW_FILES = {
    "water": "Municipal_water_uses_dataset_2005-2017.csv",
    "households": "ACS5_B11001_households_126cities_2010-2017.csv",
    "city_population": "ACS5_B01003_population_126cities_2012-2017.csv",
    "weather": "NASA_POWER_monthly_weather_126cities_2010-2017.csv",
}

# A utility is kept only when its service population is within this relative
# tolerance of the Census city population, so that Census households describe
# the same people whose water use was billed.
BOUNDARY_TOLERANCE = 0.20

MONTH_NAMES = list(calendar.month_name)[1:]
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]

# Raw inputs a user provides (the five mandatory prediction inputs)
RAW_INPUTS = ["population", "households", "month", "temp_mean_c", "precip_mm"]


# ---------------------------------------------------------------- data integration
def integrate_sources(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Join residential water use (2010-2017) with ACS households, ACS city population
    and NASA POWER weather. No rows are removed here except those outside 2010-2017 or
    without a residential value; cleaning decisions are made in notebook 03."""
    water = pd.read_csv(raw_dir / RAW_FILES["water"])
    water["date"] = pd.to_datetime(water["date"], format="%m/%d/%Y")
    water["year"] = water["date"].dt.year
    water["month"] = water["date"].dt.month
    df = water[water["year"].between(2010, 2017) & water["res_billed_gallons"].notna()].copy()

    hh = pd.read_csv(raw_dir / RAW_FILES["households"]).rename(columns={"acs5_end_year": "year"})
    df = df.merge(hh[["USCensusID", "year", "households", "households_moe"]],
                  on=["USCensusID", "year"], how="left", validate="many_to_one")

    city_pop = pd.read_csv(raw_dir / RAW_FILES["city_population"])
    df["acs_city_population"] = df["USCensusID"].map(city_pop.groupby("USCensusID")["population_acs"].mean())

    wx = pd.read_csv(raw_dir / RAW_FILES["weather"])
    wx["year"], wx["month"] = wx["yyyymm"] // 100, wx["yyyymm"] % 100
    wx = wx.rename(columns={"T2M_mean_C": "temp_mean_c", "T2M_MAX_C": "temp_max_c",
                            "PRECTOTCORR_mm_per_day": "precip_mm_per_day"})
    df = df.merge(wx[["USCensusID", "year", "month", "latitude", "longitude", "temp_mean_c",
                      "temp_max_c", "precip_mm_per_day"]],
                  on=["USCensusID", "year", "month"], how="left", validate="many_to_one")

    df["days_in_month"] = df["date"].dt.days_in_month
    df["precip_mm"] = df["precip_mm_per_day"] * df["days_in_month"]          # monthly total
    df["res_litres"] = df["res_billed_gallons"] * GALLON_TO_LITRE
    df["lpcd"] = df["res_litres"] / df["population"] / df["days_in_month"]
    df["avg_household_size"] = df["population"] / df["households"]
    df["boundary_ratio"] = df["population"] / df["acs_city_population"]
    df["state"] = df["city"].str.split(", ").str[-1]
    return df.sort_values(["USCensusID", "date"]).reset_index(drop=True)


def compatible_city_ids(df: pd.DataFrame, tolerance: float = BOUNDARY_TOLERANCE) -> set:
    """Cities whose average service population is within +/- tolerance of the Census city population."""
    city = df.groupby("USCensusID").agg(service=("population", "mean"), census=("acs_city_population", "first"))
    ratio = city["service"] / city["census"]
    return set(ratio[(ratio - 1).abs() <= tolerance].index)


# ---------------------------------------------------------------- features
def season_of(month: int) -> str:
    """Meteorological season (northern hemisphere; the training data are from the USA)."""
    return {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
            6: "Summer", 7: "Summer", 8: "Summer"}.get(int(month), "Autumn")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive every candidate feature from the five raw inputs.

    Expects columns: population, households, month, temp_mean_c, precip_mm.
    The same function is used for training data and for dashboard inputs.
    """
    out = df.copy()
    out["avg_household_size"] = out["population"] / out["households"]
    out["log_population"] = np.log10(out["population"])
    out["log_households"] = np.log10(out["households"])
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    # Warm-and-dry interaction: degrees above 10 C, damped by rainfall (outdoor-watering proxy)
    out["hot_dry_index"] = np.clip(out["temp_mean_c"] - 10, 0, None) / (1 + out["precip_mm"] / 25)
    out["season"] = out["month"].map(season_of)
    return out


WEATHER_SEASON = ["temp_mean_c", "precip_mm", "month_sin", "month_cos"]
DEMOGRAPHIC = ["log_population", "log_households", "avg_household_size"]

# Prediction approaches compared in notebook 05.
#   target: what the model predicts (all on a log scale)
#   features: model inputs
APPROACHES = {
    "A": {"name": "Per-capita from weather + season, x population",
          "target": "log_lpcd", "features": WEATHER_SEASON},
    "B": {"name": "Per-capita from demographics + weather + season, x population",
          "target": "log_lpcd", "features": WEATHER_SEASON + DEMOGRAPHIC},
    "C": {"name": "Total daily demand directly from demographics + weather + season",
          "target": "log_daily_litres", "features": WEATHER_SEASON + DEMOGRAPHIC},
    "D": {"name": "Per-household from household size + weather + season, x households",
          "target": "log_household_lpd", "features": WEATHER_SEASON + ["avg_household_size"]},
}


# Physically expected directions, enforced in gradient boosting:
# more heat -> more water, more rain -> less water
MONOTONIC = {"temp_mean_c": 1, "precip_mm": -1, "hot_dry_index": 1}

MODEL_NAMES = ["Linear Regression", "Ridge Regression", "Random Forest", "Extra Trees", "Gradient Boosting"]


def build_model(name: str, features: list, random_state: int = 42, **params):
    """Create a scikit-learn pipeline: column selection (+ scaling for linear models) -> regressor.

    Only standard scikit-learn components are used, so the saved model can be loaded with
    scikit-learn alone. Scaling is fitted inside the pipeline, i.e. only on training data.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    features = list(features)
    linear = name in ("Linear Regression", "Ridge Regression")
    preprocess = ColumnTransformer([("features", StandardScaler() if linear else "passthrough", features)],
                                   remainder="drop", verbose_feature_names_out=False)
    if name == "Linear Regression":
        reg = LinearRegression(**params)
    elif name == "Ridge Regression":
        reg = Ridge(**{"alpha": 1.0, **params})
    elif name == "Random Forest":
        reg = RandomForestRegressor(**{"n_estimators": 300, "min_samples_leaf": 40, "max_features": 0.7,
                                       "n_jobs": -1, "random_state": random_state, **params})
    elif name == "Extra Trees":
        reg = ExtraTreesRegressor(**{"n_estimators": 300, "min_samples_leaf": 40, "max_features": 0.7,
                                     "n_jobs": -1, "random_state": random_state, **params})
    elif name == "Gradient Boosting":
        reg = HistGradientBoostingRegressor(**{
            "max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 150,
            "l2_regularization": 1.0, "monotonic_cst": [MONOTONIC.get(f, 0) for f in features],
            "random_state": random_state, **params})
    else:
        raise ValueError(f"Unknown model {name}")
    return Pipeline([("preprocess", preprocess), ("model", reg)])


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Log-scale targets for the four approaches (log reduces the strong right skew)."""
    out = df.copy()
    out["log_lpcd"] = np.log(out["lpcd"])
    out["log_daily_litres"] = np.log(out["lpcd"] * out["population"])
    out["log_household_lpd"] = np.log(out["lpcd"] * out["avg_household_size"])
    return out


def to_lpcd(pred_log: np.ndarray, frame: pd.DataFrame, target: str) -> np.ndarray:
    """Convert a log-scale prediction of any approach back to litres per person per day."""
    value = np.exp(pred_log)
    if target == "log_lpcd":
        return value
    if target == "log_daily_litres":
        return value / frame["population"].to_numpy()
    if target == "log_household_lpd":
        return value / frame["avg_household_size"].to_numpy()
    raise ValueError(f"Unknown target {target}")


def days_in_month(month: int, year: int | None = None) -> int:
    """Days in the month. Without a year a non-leap year is assumed (February = 28 days)."""
    return calendar.monthrange(2023 if year is None else int(year), int(month))[1]


# ---------------------------------------------------------------- validation and prediction
HARD_LIMITS = {"temp_mean_c": (-40.0, 45.0), "precip_mm": (0.0, 1500.0), "household_size": (1.0, 15.0)}


def validate_inputs(population, households, month, temp_mean_c, precip_mm, ranges: dict | None = None):
    """Return (errors, warnings).

    errors   -> invalid input; no prediction is produced
    warnings -> valid input outside the training distribution; prediction is an extrapolation
    """
    values = {"Total population": population, "Number of households": households, "Month": month,
              "Temperature": temp_mean_c, "Rainfall": precip_mm}
    missing = [k for k, v in values.items() if v is None or (isinstance(v, float) and np.isnan(v))]
    if missing:
        return [f"Missing input: {', '.join(missing)}."], []
    try:
        population, households = float(population), float(households)
        month, temp_mean_c, precip_mm = int(month), float(temp_mean_c), float(precip_mm)
    except (TypeError, ValueError):
        return ["All inputs must be numeric."], []

    errors, warnings = [], []
    if population <= 0:
        errors.append("Total population must be greater than zero.")
    if households <= 0:
        errors.append("Number of households must be greater than zero.")
    if population > 0 and households > population:
        errors.append("Number of households cannot exceed the population (every household has at least one person).")
    if not 1 <= month <= 12:
        errors.append("Month must be between 1 and 12.")
    lo, hi = HARD_LIMITS["temp_mean_c"]
    if not lo <= temp_mean_c <= hi:
        errors.append(f"A monthly mean temperature of {temp_mean_c:g} °C is not realistic (allowed {lo:g} to {hi:g} °C).")
    if precip_mm < 0:
        errors.append("Rainfall cannot be negative.")
    elif precip_mm > HARD_LIMITS["precip_mm"][1]:
        errors.append(f"Monthly rainfall above {HARD_LIMITS['precip_mm'][1]:,.0f} mm is not realistic.")
    if population > 0 and households > 0 and households <= population:
        hh = population / households
        lo, hi = HARD_LIMITS["household_size"]
        if hh > hi:
            errors.append(f"An average household size of {hh:.1f} persons is not realistic (maximum {hi:g}).")
    if errors or not ranges:
        return errors, warnings

    checks = [("population", population, "Total population", "{:,.0f}"),
              ("avg_household_size", population / households, "Average household size", "{:.2f}"),
              ("temp_mean_c", temp_mean_c, "Monthly mean temperature", "{:.1f} °C"),
              ("precip_mm", precip_mm, "Monthly rainfall", "{:.0f} mm")]
    for key, value, label, f in checks:
        lo, hi = ranges[key]["min"], ranges[key]["max"]
        if lo <= value <= hi:
            continue
        if key == "avg_household_size":
            warnings.append(f"{label} {f.format(value)} is outside the range seen in training "
                            f"({f.format(lo)} – {f.format(hi)}). Per-household figures assume that "
                            "per-person use does not depend on household size, which could only be checked inside that range.")
        else:
            warnings.append(f"{label} {f.format(value)} is outside the training range "
                            f"({f.format(lo)} – {f.format(hi)}). The estimate is an extrapolation.")
    return errors, warnings


def predict_lpcd(model, frame: pd.DataFrame, target: str = "log_lpcd") -> np.ndarray:
    """Predict litres per person per day for a frame containing the five raw inputs."""
    feats = add_features(frame[RAW_INPUTS])
    lpcd = to_lpcd(model.predict(feats), feats, target)
    if not np.all(np.isfinite(lpcd)) or np.any(lpcd <= 0):
        raise ValueError("The model returned an invalid (non-finite or non-positive) prediction.")
    return lpcd


def predict_demand(model, population: float, households: float, month: int, temp_mean_c: float,
                   precip_mm: float, target: str = "log_lpcd", year: int | None = None) -> dict:
    """Predict per-capita demand and derive every required output consistently.

        per household L/day = LPCD x average household size
        total L/day         = LPCD x population
        total monthly       = total daily x days in the month (February = 28 days unless a year is given)
    """
    row = pd.DataFrame([{"population": float(population), "households": float(households), "month": int(month),
                         "temp_mean_c": float(temp_mean_c), "precip_mm": float(precip_mm)}])
    lpcd = float(predict_lpcd(model, row, target)[0])
    hh_size = float(population) / float(households)
    n_days = days_in_month(month, year)
    daily_l = lpcd * float(population)
    return {
        "avg_household_size": hh_size,
        "lpcd": lpcd,
        "per_household_lpd": lpcd * hh_size,
        "total_daily_litres": daily_l,
        "total_daily_m3": daily_l / 1000.0,
        "days_in_month": n_days,
        "total_monthly_litres": daily_l * n_days,
        "total_monthly_m3": daily_l * n_days / 1000.0,
    }


# ---------------------------------------------------------------- anomaly detection
def detect_anomalies(frame: pd.DataFrame, z_threshold: float = 3.0, yoy_threshold: float = 60.0) -> pd.DataFrame:
    """Flag unusual months in historical records.

    Expected use = out-of-sample model prediction x the city's typical ratio (actual / predicted)
    for the same calendar month in the OTHER years (leave-one-year-out median). This removes the
    city's permanent level and its own seasonal amplitude, so only unusual months stand out.

    Requires columns: USCensusID, date, month, population, lpcd, pred_lpcd, res_litres.
    """
    a = frame.sort_values(["USCensusID", "date"]).copy()
    a["log_ratio"] = np.log(a["lpcd"] / a["pred_lpcd"])

    def loo_median(x):
        v = x.to_numpy()
        return pd.Series([np.median(np.delete(v, i)) if len(v) > 1 else np.nan for i in range(len(v))], index=x.index)

    a["city_month_bias"] = a.groupby(["USCensusID", "month"])["log_ratio"].transform(loo_median)
    a["city_month_bias"] = a["city_month_bias"].fillna(a.groupby("USCensusID")["log_ratio"].transform("median"))
    a["residual"] = a["log_ratio"] - a["city_month_bias"]
    mad = a.groupby("USCensusID")["residual"].transform(lambda r: (r - r.median()).abs().median()) * 1.4826
    a["z_score"] = a["residual"] / mad
    a["expected_lpcd"] = a["pred_lpcd"] * np.exp(a["city_month_bias"])
    a["deviation_pct"] = 100 * (a["lpcd"] / a["expected_lpcd"] - 1)
    a["yoy_change_pct"] = 100 * (a["res_litres"] / a.groupby(["USCensusID", "month"])["res_litres"].shift(1) - 1)

    a["anomaly_type"] = "Normal"
    a.loc[a["yoy_change_pct"].abs() > yoy_threshold, "anomaly_type"] = "Unexpected change"
    a.loc[a["z_score"] < -z_threshold, "anomaly_type"] = "Unusually low"
    a.loc[a["z_score"] > z_threshold, "anomaly_type"] = "Unusually high"
    return a
