"""
Dataset loading, CSV upload validation, provenance tracking, and compatibility
checking for CANINEX.

Keeps synthetic reference data strictly separated from externally supplied
experimental measurements (whose labels are marked UNVERIFIED_EXTERNAL).
"""
import io
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.features import (
    ENV_NUMERIC_COLS,
    SENSOR_COLS,
    get_timeseries_columns,
    has_genuine_timeseries_columns,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
MAX_UPLOAD_ROWS = 50000
MAX_UPLOAD_COLS = 250


def sanitize_filename(name: str) -> str:
    clean = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", clean)


def load_uploaded_csv(file_bytes: bytes, filename: str) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Safely parse an uploaded CSV buffer with size, extension, and shape guards."""
    errors: List[str] = []
    safe_name = sanitize_filename(filename)
    if not safe_name.lower().endswith(".csv"):
        errors.append(f"Unsupported file extension for '{safe_name}'. Only .csv files are accepted.")
        return None, errors
    if len(file_bytes) == 0:
        errors.append("Uploaded CSV file is empty.")
        return None, errors
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        errors.append(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
        return None, errors

    try:
        df = pd.read_csv(io.BytesIO(file_bytes), nrows=MAX_UPLOAD_ROWS + 1)
    except Exception as exc:
        errors.append(f"Failed to parse CSV safely: {exc}")
        return None, errors

    if len(df) == 0:
        errors.append("CSV parsed successfully but contains 0 rows.")
        return None, errors
    if len(df) > MAX_UPLOAD_ROWS:
        errors.append(f"CSV exceeds maximum row limit ({MAX_UPLOAD_ROWS:,} rows).")
        return None, errors
    if df.shape[1] > MAX_UPLOAD_COLS:
        errors.append(f"CSV exceeds maximum column limit ({MAX_UPLOAD_COLS} columns).")
        return None, errors

    return df, errors


def validate_external_dataset(
    df: pd.DataFrame,
    provenance: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Validate an externally supplied experimental CSV and build a data-quality report."""
    errors: List[str] = []
    warnings: List[str] = []

    missing_sensors = [c for c in SENSOR_COLS if c not in df.columns]
    if missing_sensors:
        errors.append(f"Missing required sensor columns: {missing_sensors}")

    has_label = "label" in df.columns
    if not has_label:
        warnings.append("No 'label' column detected — dataset can be inspected or batch-screened, not supervised-trained.")

    missing_env = [c for c in ENV_NUMERIC_COLS if c not in df.columns]
    if missing_env:
        warnings.append(
            f"Optional environmental columns absent ({missing_env}); "
            "median training values will be imputed if screened against a CANINEX model."
        )

    if "session_id" not in df.columns:
        warnings.append(
            "No 'session_id' column provided — session-grouped cross-validation is unavailable for this file."
        )

    # Numeric & missing-value audit on present sensor/environmental columns
    numeric_check_cols = [c for c in SENSOR_COLS + ENV_NUMERIC_COLS if c in df.columns]
    non_numeric_issues: Dict[str, int] = {}
    missing_counts: Dict[str, int] = {}
    constant_sensors: List[str] = []
    extreme_outlier_cols: List[str] = []

    for col in numeric_check_cols:
        raw_na = int(df[col].isna().sum())
        coerced = pd.to_numeric(df[col], errors="coerce")
        coerced_na = int(coerced.isna().sum())
        non_num = coerced_na - raw_na
        if non_num > 0:
            non_numeric_issues[col] = non_num
            errors.append(f"Column '{col}' contains {non_num} non-numeric value(s).")
        if coerced_na > 0:
            missing_counts[col] = coerced_na

        valid = coerced.dropna()
        if len(valid) > 1 and col in SENSOR_COLS:
            std = float(valid.std())
            if std == 0.0:
                constant_sensors.append(col)
            elif std > 0:
                z_max = float(np.max(np.abs((valid - valid.mean()) / std)))
                if z_max > 6.0:
                    extreme_outlier_cols.append(col)

    if missing_counts:
        warnings.append(f"Missing/NaN entries detected in {len(missing_counts)} numeric column(s).")
    if constant_sensors:
        warnings.append(f"Zero-variance sensor column(s): {constant_sensors}")
    if extreme_outlier_cols:
        warnings.append(f"Extreme outliers (|z| > 6) detected in: {extreme_outlier_cols}")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} exact duplicate row(s).")

    ts_cols = get_timeseries_columns(df)
    has_ts = has_genuine_timeseries_columns(df)

    total_cells = max(1, int(df.shape[0] * df.shape[1]))
    total_missing = int(df.isna().sum().sum())
    missing_pct = round(100.0 * total_missing / total_cells, 2)

    if errors:
        quality_grade = "Invalid"
    elif missing_pct > 10.0 or len(constant_sensors) >= 2:
        quality_grade = "Poor"
    elif warnings:
        quality_grade = "Acceptable"
    else:
        quality_grade = "Good"

    class_dist = (
        df["label"].astype(str).value_counts().to_dict() if has_label else {}
    )

    prov = dict(provenance or {})
    prov.setdefault("source_name", "User-supplied CSV")
    prov.setdefault("instrument_type", "Unspecified external sensor array")
    prov.setdefault("reference_method", "Unverified / Not stated")
    prov.setdefault("license_info", "User-supplied")
    prov["label_verification_status"] = "UNVERIFIED_EXTERNAL"
    prov["is_synthetic_flag_in_file"] = (
        bool(df["is_synthetic"].all()) if "is_synthetic" in df.columns else False
    )

    return {
        "is_valid": len(errors) == 0,
        "quality_grade": quality_grade,
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "total_missing_cells": total_missing,
        "missing_percentage": missing_pct,
        "missing_by_column": missing_counts,
        "non_numeric_issues": non_numeric_issues,
        "duplicate_rows": dup_count,
        "constant_sensors": constant_sensors,
        "extreme_outlier_cols": extreme_outlier_cols,
        "has_label": has_label,
        "class_distribution": class_dist,
        "has_timeseries_features": has_ts,
        "timeseries_columns_count": len(ts_cols),
        "errors": errors,
        "warnings": warnings,
        "provenance": prov,
    }


def check_model_compatibility(df: pd.DataFrame, bundle: Dict[str, Any]) -> Dict[str, Any]:
    """Check train/test compatibility between an external CSV and a trained CANINEX bundle."""
    required_sensors = [c for c in SENSOR_COLS if c in df.columns]
    missing_sensors = [c for c in SENSOR_COLS if c not in df.columns]

    bundle_ts = bool(bundle.get("has_timeseries_features", False))
    csv_ts = has_genuine_timeseries_columns(df)
    ts_note = (
        "Compatible: both model and dataset include time-series features."
        if (bundle_ts and csv_ts)
        else (
            "Model trained with simulated time-series features; uploaded CSV contains 8-channel "
            "tabular readings only. Missing ts_* columns will be median-imputed if scored, "
            "or you may train a separate external tabular model without fabricating time-series."
            if (bundle_ts and not csv_ts)
            else "Tabular 8-channel schema compatible."
        )
    )

    model_classes = set(str(c) for c in bundle["label_encoder"].classes_)
    if "label" in df.columns:
        csv_classes = set(df["label"].astype(str).unique())
        shared_classes = sorted(model_classes & csv_classes)
        unseen_classes = sorted(csv_classes - model_classes)
    else:
        shared_classes = []
        unseen_classes = []

    can_score = len(missing_sensors) == 0
    can_train_separate = (
        len(missing_sensors) == 0
        and "label" in df.columns
        and df["label"].nunique() >= 2
        and len(df) >= 20
    )

    return {
        "can_score_against_bundle": can_score,
        "can_train_separate_experimental_model": can_train_separate,
        "present_sensors": required_sensors,
        "missing_sensors": missing_sensors,
        "bundle_uses_timeseries": bundle_ts,
        "dataset_has_timeseries": csv_ts,
        "timeseries_compatibility_note": ts_note,
        "shared_classes": shared_classes,
        "unseen_external_classes": unseen_classes,
    }
