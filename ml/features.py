"""
Feature extraction and preprocessing helpers for the CANINEX ML pipeline.

Supports two authentic data regimes without fabricating missing measurements:
  1. Full time-series + tabular data (when genuine `ts_*` features extracted
     from observed time-series curves are present in the dataset).
  2. Tabular 8-channel data (sensor_1..sensor_8 + temperature, humidity,
     environment/scenario, plus cross-channel summary statistics derived
     directly from the 8 channels).

Artificial time-series features are NEVER generated when the input dataset
lacks time-series measurements.
"""
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SENSOR_COLS = [f"sensor_{i}" for i in range(1, 9)]
ENV_NUMERIC_COLS = ["humidity", "temperature"]
NUMERIC_COLS = SENSOR_COLS + ENV_NUMERIC_COLS
CROSS_CHANNEL_COLS = [
    "cross_channel_mean",
    "cross_channel_std",
    "cross_channel_max",
    "cross_channel_min",
    "cross_channel_range",
]
OPTIONAL_CATEGORICAL_COLS = ["scenario", "environment"]


def get_timeseries_columns(df: pd.DataFrame) -> List[str]:
    """Return sorted list of genuine time-series feature columns present in df."""
    return sorted([c for c in df.columns if c.startswith("ts_")])


def has_genuine_timeseries_columns(df: pd.DataFrame) -> bool:
    """True only when genuine time-series summary columns exist and are not all NaN."""
    ts_cols = get_timeseries_columns(df)
    if not ts_cols:
        return False
    return not df[ts_cols].isna().all().all()


def add_cross_channel_features(df_numeric: pd.DataFrame) -> pd.DataFrame:
    """Compute genuine cross-channel summary relationships from sensor_1..sensor_8."""
    out = df_numeric.copy()
    sensor_vals = out[SENSOR_COLS].values.astype(float)
    # Use nan-aware aggregations so missing channels degrade gracefully
    with np.errstate(all="ignore"):
        out["cross_channel_mean"] = np.nanmean(sensor_vals, axis=1)
        out["cross_channel_std"] = np.nanstd(sensor_vals, axis=1)
        out["cross_channel_max"] = np.nanmax(sensor_vals, axis=1)
        out["cross_channel_min"] = np.nanmin(sensor_vals, axis=1)
        out["cross_channel_range"] = out["cross_channel_max"] - out["cross_channel_min"]
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build a numeric feature matrix (backward-compatible strict validator).

    Raises ValueError if required columns are missing or contain non-numeric
    / missing values.
    """
    missing = [c for c in NUMERIC_COLS + ["environment"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    feats = df[NUMERIC_COLS].copy()
    for col in NUMERIC_COLS:
        feats[col] = pd.to_numeric(feats[col], errors="coerce")
    if feats.isna().any().any():
        raise ValueError("Non-numeric or missing values found in sensor/environmental columns")

    feats = add_cross_channel_features(feats)

    ts_cols = get_timeseries_columns(df)
    if ts_cols and not df[ts_cols].isna().all().all():
        for col in ts_cols:
            feats[col] = pd.to_numeric(df[col], errors="coerce")
        if feats[ts_cols].isna().any().any():
            raise ValueError("Non-numeric or missing values found in time-series columns")

    env_dummies = pd.get_dummies(df["environment"], prefix="env")
    return pd.concat([feats, env_dummies], axis=1)


def prepare_pipeline_inputs(
    df: pd.DataFrame,
    include_timeseries: str = "auto",
) -> Tuple[pd.DataFrame, List[str], List[str], bool]:
    """Prepare raw (unscaled, unencoded) DataFrame + column lists for an
    sklearn Pipeline / ColumnTransformer so all preprocessing happens strictly
    inside cross-validation folds without data leakage.

    Returns (X_df, numeric_cols, categorical_cols, used_timeseries).
    """
    missing_sensors = [c for c in SENSOR_COLS if c not in df.columns]
    if missing_sensors:
        raise ValueError(f"Dataset missing required sensor columns: {missing_sensors}")

    work = pd.DataFrame(index=df.index)
    num_cols: List[str] = []

    for col in SENSOR_COLS:
        work[col] = pd.to_numeric(df[col], errors="coerce")
        num_cols.append(col)

    for col in ENV_NUMERIC_COLS:
        if col in df.columns:
            work[col] = pd.to_numeric(df[col], errors="coerce")
            num_cols.append(col)

    if "duration_s" in df.columns and not df["duration_s"].isna().all():
        work["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce")
        num_cols.append("duration_s")

    work = add_cross_channel_features(work)
    num_cols.extend(CROSS_CHANNEL_COLS)

    ts_cols = get_timeseries_columns(df)
    used_ts = False
    if include_timeseries == "never":
        used_ts = False
    elif include_timeseries in ("auto", "always") and ts_cols:
        if not df[ts_cols].isna().all().all():
            for col in ts_cols:
                work[col] = pd.to_numeric(df[col], errors="coerce")
                num_cols.append(col)
            used_ts = True

    cat_cols: List[str] = []
    for col in OPTIONAL_CATEGORICAL_COLS:
        if col in df.columns:
            work[col] = df[col].fillna("unspecified").astype(str)
            cat_cols.append(col)

    return work, num_cols, cat_cols, used_ts


def build_sklearn_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for Pipeline execution."""
    transformers = [
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_cols,
        )
    ]
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")
