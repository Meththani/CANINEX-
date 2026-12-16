"""
Conservative inference and unknown-substance / OOD gate for CANINEX.

Never forces every input into a target drug category. Supports explicit
screening outcomes:
  - POSSIBLE TARGET SIGNATURE MATCH
  - NO RECOGNISED TARGET SIGNATURE
  - UNKNOWN PATTERN
  - INCONCLUSIVE RESULT
  - POOR-QUALITY MEASUREMENT
  - INVALID INPUT

Never claims that software probabilities measure the probability that a real
substance is present or consumed by a person.
"""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from simulator.profiles import get_class_display_name
from utils.constants import TARGET_CLASSES
from utils.disclaimers import REPORT_LIMITATIONS_NOTICE

from .features import SENSOR_COLS

CONFIDENCE_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.15
ENTROPY_THRESHOLD = 0.80

DISCLAIMER = (
    "Synthetic screening result only. This output reflects similarity between a "
    "simulated or externally supplied sensor pattern and a reference class. "
    "It is NOT proof of consumption, intoxication, impairment, or the presence "
    "of any real controlled substance, and must never be used as forensic "
    "evidence or for real-world enforcement decisions."
)


def _normalized_entropy(probs: np.ndarray) -> float:
    probs = np.clip(probs, 1e-9, 1.0)
    ent = -np.sum(probs * np.log(probs))
    max_ent = np.log(len(probs))
    return float(ent / max_ent) if max_ent > 0 else 0.0


def _invalid_result(
    bundle: Dict[str, Any],
    model_name: str,
    reasons: List[str],
    quality_label: str = "Invalid",
) -> Dict[str, Any]:
    class_names = list(bundle["label_encoder"].classes_)
    return {
        "mode": bundle.get("mode", "caninex"),
        "model_used": model_name,
        "model_version": bundle.get("model_version", "2.0.0"),
        "bundle_id": bundle.get("bundle_id", "unknown"),
        "screening_status": "INVALID INPUT",
        "top_prediction": "INVALID INPUT",
        "reference_class_display": "Invalid / Unusable Input",
        "raw_top_class": None,
        "confidence": 0.0,
        "margin": 0.0,
        "normalized_entropy": 1.0,
        "ood_score": None,
        "is_ood": True,
        "is_unknown": True,
        "measurement_quality": quality_label,
        "uncertainty_reasons": reasons,
        "class_probabilities": {c: 0.0 for c in class_names},
        "disclaimer": DISCLAIMER,
        "limitations_notice": REPORT_LIMITATIONS_NOTICE,
    }


def _compute_ood_distance(bundle: Dict[str, Any], df_row: pd.DataFrame) -> Dict[str, Any]:
    ood_cfg = bundle.get("ood_calibration")
    if not ood_cfg:
        return {"ood_distance": 0.0, "distance_threshold": 999.0, "is_ood": False}

    centroids = ood_cfg.get("centroids", {})
    if not centroids:
        return {"ood_distance": 0.0, "distance_threshold": 999.0, "is_ood": False}

    medians = ood_cfg.get("sensor_medians", {})
    sens_vals = []
    for col in ood_cfg["sensor_cols"]:
        val = pd.to_numeric(df_row[col].iloc[0], errors="coerce")
        if np.isnan(val):
            val = medians.get(col, 0.0)
        sens_vals.append(float(val))

    X_sens = np.array([sens_vals], dtype=float)
    X_scaled = ood_cfg["scaler"].transform(X_sens)[0]
    centroid_mat = np.array(list(centroids.values()), dtype=float)
    min_dist = float(np.linalg.norm(centroid_mat - X_scaled[None, :], axis=1).min())
    thresh = float(ood_cfg.get("distance_threshold", 5.0))

    return {
        "ood_distance": round(min_dist, 4),
        "distance_threshold": round(thresh, 4),
        "is_ood": bool(min_dist > thresh),
    }


def classify_sample(
    bundle: Dict[str, Any],
    sample_row: Dict[str, Any],
    model_name: Optional[str] = None,
    measurement_quality: Optional[str] = None,
) -> Dict[str, Any]:
    """Run conservative screening inference with quality, OOD, and uncertainty gates.

    sample_row should contain sensor_1..sensor_8 and environmental fields
    (humidity, temperature, environment, scenario). Optional genuine `ts_*`
    columns are used automatically if the model expects them and they are
    provided; otherwise pipelines handle imputation cleanly.
    """
    model_name = model_name or bundle["best_model"]
    if model_name not in bundle["models"]:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(bundle['models'].keys())}")
    model = bundle["models"][model_name]
    le = bundle["label_encoder"]

    # 1. Input validity check
    missing_cols = [c for c in SENSOR_COLS if c not in sample_row]
    if missing_cols:
        return _invalid_result(
            bundle,
            model_name,
            [f"Missing required sensor fields: {missing_cols}"],
        )

    sensor_vals = []
    invalid_numeric = []
    nan_sensors = []
    for col in SENSOR_COLS:
        raw_val = sample_row.get(col)
        if raw_val is None:
            nan_sensors.append(col)
            sensor_vals.append(np.nan)
            continue
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            invalid_numeric.append(col)
            sensor_vals.append(np.nan)
            continue
        if np.isinf(num_val):
            invalid_numeric.append(col)
            sensor_vals.append(np.nan)
        elif np.isnan(num_val):
            nan_sensors.append(col)
            sensor_vals.append(np.nan)
        else:
            sensor_vals.append(num_val)

    if invalid_numeric:
        return _invalid_result(
            bundle,
            model_name,
            [f"Non-numeric or infinite sensor values in: {invalid_numeric}"],
        )

    if len(nan_sensors) >= 2:
        return _invalid_result(
            bundle,
            model_name,
            [f"Too many missing sensor channels ({len(nan_sensors)}/8): {nan_sensors}"],
        )

    # Check temperature / humidity sanity if supplied
    for env_col in ("humidity", "temperature"):
        if env_col in sample_row and sample_row[env_col] is not None:
            try:
                v = float(sample_row[env_col])
                if np.isnan(v) or np.isinf(v):
                    return _invalid_result(bundle, model_name, [f"Invalid {env_col} value"])
            except (TypeError, ValueError):
                return _invalid_result(bundle, model_name, [f"Non-numeric {env_col} value"])

    if measurement_quality == "Invalid":
        return _invalid_result(
            bundle,
            model_name,
            ["Measurement quality graded as Invalid due to sensor faults or missing channels."],
            quality_label="Invalid",
        )

    # 2. Prepare aligned DataFrame for Pipeline
    row_copy = dict(sample_row)
    # Compute cross-channel stats matching ml.features.prepare_pipeline_inputs
    arr = np.array(sensor_vals, dtype=float)
    with np.errstate(all="ignore"):
        row_copy.setdefault("cross_channel_mean", float(np.nanmean(arr)))
        row_copy.setdefault("cross_channel_std", float(np.nanstd(arr)))
        row_copy.setdefault("cross_channel_max", float(np.nanmax(arr)))
        row_copy.setdefault("cross_channel_min", float(np.nanmin(arr)))
        row_copy.setdefault(
            "cross_channel_range",
            float(np.nanmax(arr) - np.nanmin(arr)),
        )

    feature_cols = bundle["feature_columns"]
    cat_cols = set(bundle.get("categorical_columns", []))
    aligned = {}
    for col in feature_cols:
        if col in cat_cols:
            val = row_copy.get(col, "unspecified")
            aligned[col] = "unspecified" if val is None else str(val)
        else:
            val = row_copy.get(col, np.nan)
            try:
                aligned[col] = float(val) if val is not None else np.nan
            except (TypeError, ValueError):
                aligned[col] = np.nan

    X_df = pd.DataFrame([aligned], columns=feature_cols)

    # Support legacy bundles (scaler + raw model) as well as new Pipeline bundles
    if "scaler" in bundle and not hasattr(model, "named_steps"):
        X_in = bundle["scaler"].transform(X_df.values)
    else:
        X_in = X_df

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_in)[0]
    else:
        pred = model.predict(X_in)[0]
        probs = np.zeros(len(le.classes_))
        probs[pred] = 1.0

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    raw_top_label = str(le.classes_[top_idx])
    top_conf = float(probs[top_idx])
    margin = float(probs[top_idx] - probs[order[1]]) if len(order) > 1 else 1.0
    entropy = _normalized_entropy(probs)

    thresholds = bundle.get("uncertainty_thresholds", {})
    conf_thresh = float(thresholds.get("confidence_threshold", CONFIDENCE_THRESHOLD))
    margin_thresh = float(thresholds.get("margin_threshold", MARGIN_THRESHOLD))
    entropy_thresh = float(thresholds.get("entropy_threshold", ENTROPY_THRESHOLD))

    ood_info = _compute_ood_distance(bundle, X_df)
    is_ood = ood_info["is_ood"]

    reasons: List[str] = []
    if nan_sensors:
        reasons.append(f"Missing sensor reading on {nan_sensors[0]}")
    if measurement_quality == "Poor":
        reasons.append("Measurement quality is Poor (elevated noise/drift/fault)")
    if is_ood:
        reasons.append(
            f"Feature-space OOD distance ({ood_info['ood_distance']:.2f}) exceeds "
            f"validation threshold ({ood_info['distance_threshold']:.2f})"
        )
    if top_conf < conf_thresh:
        reasons.append(f"Top confidence ({top_conf:.2f}) below threshold ({conf_thresh:.2f})")
    if margin < margin_thresh:
        reasons.append(f"Top-2 class margin ({margin:.2f}) below threshold ({margin_thresh:.2f})")
    if entropy > entropy_thresh:
        reasons.append(f"Prediction entropy ({entropy:.2f}) above threshold ({entropy_thresh:.2f})")
    if raw_top_label == "other_unknown":
        reasons.append("Matched uncatalogued reference bucket ('other_unknown')")

    # 3. Determine conservative CANINEX screening status
    eff_quality = measurement_quality or ("Poor" if nan_sensors else "Acceptable")
    if measurement_quality == "Poor" or len(nan_sensors) == 1:
        screening_status = "POOR-QUALITY MEASUREMENT"
        top_prediction = "POOR-QUALITY MEASUREMENT"
        ref_display = "Unreliable Measurement Quality — Repeat Screening Recommended"
        is_unknown = True
    elif is_ood or raw_top_label == "other_unknown":
        screening_status = "UNKNOWN PATTERN"
        top_prediction = "UNKNOWN / INCONCLUSIVE"
        ref_display = "Unknown Pattern (Outside Known Reference Profiles)"
        is_unknown = True
    elif top_conf < conf_thresh or margin < margin_thresh or entropy > entropy_thresh:
        screening_status = "INCONCLUSIVE RESULT"
        top_prediction = "UNKNOWN / INCONCLUSIVE"
        ref_display = "Inconclusive Pattern — Ambiguous Multi-Class Similarity"
        is_unknown = True
    elif raw_top_label not in TARGET_CLASSES:
        screening_status = "NO RECOGNISED TARGET SIGNATURE"
        top_prediction = raw_top_label
        ref_display = (
            f"No recognised target signature in available reference classes "
            f"({get_class_display_name(raw_top_label)})"
        )
        is_unknown = False
    else:
        screening_status = "POSSIBLE TARGET SIGNATURE MATCH"
        top_prediction = raw_top_label
        ref_display = get_class_display_name(raw_top_label)
        is_unknown = False

    class_probs = {str(le.classes_[i]): float(probs[i]) for i in range(len(probs))}

    return {
        "mode": bundle.get("mode", "caninex"),
        "model_used": model_name,
        "model_version": bundle.get("model_version", "2.0.0"),
        "bundle_id": bundle.get("bundle_id", "unknown"),
        "screening_status": screening_status,
        "top_prediction": top_prediction,
        "raw_top_class": raw_top_label,
        "reference_class_display": ref_display,
        "confidence": top_conf,
        "margin": margin,
        "normalized_entropy": entropy,
        "ood_score": ood_info["ood_distance"],
        "ood_threshold": ood_info["distance_threshold"],
        "is_ood": is_ood,
        "is_unknown": bool(is_unknown),
        "measurement_quality": eff_quality,
        "uncertainty_reasons": reasons,
        "class_probabilities": class_probs,
        "disclaimer": DISCLAIMER,
        "limitations_notice": REPORT_LIMITATIONS_NOTICE,
    }
