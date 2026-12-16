"""
Reproducible, leak-free model training pipeline for CANINEX.

Implements:
  1. Session-aware train_val / untouched test splitting (zero session leakage).
  2. Preprocessing strictly inside sklearn Pipelines during GroupKFold CV.
  3. Validation-only model selection (untouched test set used once at end).
  4. Out-of-distribution (OOD) distance & uncertainty threshold calibration on
     validation data only.
  5. Model versioning and provenance tracking.
"""
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from .data_split import (
    assert_no_session_leakage,
    choose_cv_splitter,
    session_train_test_split,
)
from .evaluate import evaluate_predictions
from .features import (
    SENSOR_COLS,
    build_sklearn_preprocessor,
    prepare_pipeline_inputs,
)

SEED = 42
MODEL_VERSION = "2.0.0"


def align_columns(df: pd.DataFrame, reference_cols) -> pd.DataFrame:
    """Align a feature frame to the reference column set/order."""
    return df.reindex(columns=reference_cols, fill_value=0)


def _build_estimators(seed: int = SEED) -> Dict[str, Any]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=250, max_depth=None, random_state=seed, n_jobs=1
        ),
        "svm": CalibratedClassifierCV(
            SVC(kernel="rbf", C=4.0, random_state=seed), cv=3
        ),
        "logistic_regression": LogisticRegression(
            max_iter=2000, random_state=seed
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=100, max_depth=6, learning_rate=0.1, random_state=seed
        ),
    }


def _compute_bundle_id(
    df: pd.DataFrame,
    mode_name: str,
    seed: int,
    used_ts: bool,
) -> str:
    h = hashlib.sha256()
    h.update(f"{MODEL_VERSION}|{mode_name}|{seed}|{used_ts}|{len(df)}|{list(df.columns)}".encode("utf-8"))
    return f"CNX-MDL-{h.hexdigest()[:10].upper()}"


def _fit_ood_calibration(
    df_train_val: pd.DataFrame,
    y_train_val: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Fit a standardized class-centroid distance OOD detector on train_val only.

    Uses only the 8 sensor channels (imputed with train_val median) so OOD
    detection remains robust even when environmental metadata varies.
    """
    sensor_df = df_train_val[SENSOR_COLS].apply(pd.to_numeric, errors="coerce")
    medians = sensor_df.median().fillna(0.0).to_dict()
    X_sens = sensor_df.fillna(medians).values.astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sens)

    centroids: Dict[str, List[float]] = {}
    in_dist_classes = [c for c in class_names if c != "other_unknown"]
    min_dists: List[float] = []

    for idx, cls in enumerate(class_names):
        if cls not in in_dist_classes:
            continue
        mask = y_train_val == idx
        if mask.any():
            centroids[cls] = X_scaled[mask].mean(axis=0).tolist()

    if centroids:
        centroid_mat = np.array(list(centroids.values()), dtype=float)
        for idx, cls in enumerate(class_names):
            if cls not in in_dist_classes:
                continue
            mask = y_train_val == idx
            if mask.any():
                pts = X_scaled[mask]
                dists = np.linalg.norm(pts[:, None, :] - centroid_mat[None, :, :], axis=2).min(axis=1)
                min_dists.extend(dists.tolist())

    if min_dists:
        p99 = float(np.percentile(min_dists, 99.0))
        threshold = max(p99 * 1.35, 3.5)
    else:
        threshold = 5.0

    return {
        "sensor_cols": list(SENSOR_COLS),
        "sensor_medians": {k: float(v) for k, v in medians.items()},
        "scaler": scaler,
        "centroids": centroids,
        "distance_threshold": float(threshold),
    }


def _calibrate_uncertainty_thresholds(
    oof_proba: Optional[np.ndarray],
    y_train_val: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    """Derive conservative uncertainty thresholds from train_val OOF probabilities."""
    conf_thresh = 0.65
    margin_thresh = 0.15
    entropy_thresh = 0.80

    if oof_proba is not None and len(oof_proba) >= 10:
        sorted_p = np.sort(oof_proba, axis=1)[:, ::-1]
        top_p = sorted_p[:, 0]
        pred_cls = np.argmax(oof_proba, axis=1)
        correct_mask = pred_cls == y_train_val

        # Exclude 'other_unknown' when tuning known-class acceptance floor
        if "other_unknown" in class_names:
            unk_idx = class_names.index("other_unknown")
            known_correct = correct_mask & (y_train_val != unk_idx)
        else:
            known_correct = correct_mask

        if known_correct.sum() >= 10:
            # Conservative floor derived from validation OOF known-correct 10th percentile
            q10 = float(np.percentile(top_p[known_correct], 10))
            conf_thresh = float(np.clip(q10 * 0.85, 0.60, 0.72))

    return {
        "confidence_threshold": round(conf_thresh, 4),
        "margin_threshold": round(margin_thresh, 4),
        "entropy_threshold": round(entropy_thresh, 4),
    }


def train_mode(
    csv_path,
    model_out_path,
    mode_name: str = "caninex",
    seed: int = SEED,
    n_cv_splits: int = 4,
    include_timeseries: str = "auto",
    data_source: str = "CANINEX Synthetic Simulator",
    label_verification_status: str = "SYNTHETIC_ILLUSTRATIVE",
    is_synthetic: bool = True,
) -> Dict[str, Any]:
    """Train and validate CANINEX candidate models without data leakage.

    Selects the best model strictly from grouped cross-validation on
    train_val, then evaluates once on the untouched holdout test split.
    """
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column")
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least 2 classes to train")

    X_df, num_cols, cat_cols, used_ts = prepare_pipeline_inputs(
        df, include_timeseries=include_timeseries
    )
    feature_columns = list(X_df.columns)

    le = LabelEncoder()
    y = le.fit_transform(df["label"].astype(str))
    class_names = list(le.classes_)

    if "session_id" in df.columns and df["session_id"].nunique() >= 2:
        groups = df["session_id"].astype(str).values
        session_grouped = True
    else:
        groups = np.array([f"row_{i}" for i in range(len(df))])
        session_grouped = False

    train_idx, test_idx = session_train_test_split(X_df, y, groups, test_size=0.25, seed=seed)
    if session_grouped:
        assert_no_session_leakage(groups, train_idx, test_idx)

    X_train_val = X_df.iloc[train_idx].reset_index(drop=True)
    X_test = X_df.iloc[test_idx].reset_index(drop=True)
    y_train_val = y[train_idx]
    y_test = y[test_idx]
    groups_train_val = groups[train_idx]

    cv_splitter, used_group_cv = choose_cv_splitter(
        groups_train_val, y_train_val, max_splits=n_cv_splits, seed=seed
    )

    estimators = _build_estimators(seed=seed)
    val_results: Dict[str, Dict[str, Any]] = {}
    test_results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}
    oof_probas: Dict[str, Optional[np.ndarray]] = {}

    for name, estimator in estimators.items():
        preproc = build_sklearn_preprocessor(num_cols, cat_cols)
        pipe = Pipeline(steps=[("preprocessor", preproc), ("classifier", estimator)])

        split_args = (X_train_val, y_train_val, groups_train_val) if used_group_cv else (X_train_val, y_train_val)
        n_samples_tv = len(y_train_val)
        n_classes = len(class_names)
        oof_pred = np.empty(n_samples_tv, dtype=int)
        oof_proba = np.zeros((n_samples_tv, n_classes), dtype=float)
        fold_f1s: List[float] = []
        fold_bals: List[float] = []

        try:
            for tr_f, va_f in cv_splitter.split(*split_args):
                fold_pipe = Pipeline(
                    steps=[
                        ("preprocessor", build_sklearn_preprocessor(num_cols, cat_cols)),
                        ("classifier", _build_estimators(seed=seed)[name]),
                    ]
                )
                fold_pipe.fit(X_train_val.iloc[tr_f], y_train_val[tr_f])
                f_pred = fold_pipe.predict(X_train_val.iloc[va_f])
                oof_pred[va_f] = f_pred
                fold_f1s.append(float(f1_score(y_train_val[va_f], f_pred, average="macro", zero_division=0)))
                fold_bals.append(float(balanced_accuracy_score(y_train_val[va_f], f_pred)))

                if hasattr(fold_pipe, "predict_proba"):
                    f_proba = fold_pipe.predict_proba(X_train_val.iloc[va_f])
                    # Align probabilities if a fold missed a rare class
                    fold_classes = fold_pipe.named_steps["classifier"].classes_
                    if len(fold_classes) == n_classes:
                        oof_proba[va_f] = f_proba
                    else:
                        for c_idx, cls_id in enumerate(fold_classes):
                            oof_proba[va_f, int(cls_id)] = f_proba[:, c_idx]
            cv_f1_mean = float(np.mean(fold_f1s))
            cv_f1_std = float(np.std(fold_f1s))
            cv_bal_mean = float(np.mean(fold_bals))
            cv_bal_std = float(np.std(fold_bals))
        except ValueError:
            oof_pred = None
            oof_proba = None
            cv_f1_mean = float("nan")
            cv_f1_std = 0.0
            cv_bal_mean = float("nan")
            cv_bal_std = 0.0

        oof_probas[name] = oof_proba
        if oof_pred is not None:
            v_metrics = evaluate_predictions(y_train_val, oof_pred, oof_proba, class_names)
        else:
            v_metrics = {
                "accuracy": 0.0,
                "balanced_accuracy": 0.0,
                "precision_macro": 0.0,
                "recall_macro": 0.0,
                "f1_macro": 0.0,
                "roc_auc_macro": None,
            }

        if np.isnan(cv_f1_mean):
            cv_f1_mean = float(v_metrics["f1_macro"])
        if np.isnan(cv_bal_mean):
            cv_bal_mean = float(v_metrics["balanced_accuracy"])

        v_metrics["cv_f1_macro_mean"] = cv_f1_mean
        v_metrics["cv_f1_macro_std"] = cv_f1_std
        v_metrics["cv_balanced_acc_mean"] = cv_bal_mean
        v_metrics["cv_balanced_acc_std"] = cv_bal_std
        val_results[name] = v_metrics

        # Fit final pipeline on full train_val, evaluate ONCE on untouched test
        pipe.fit(X_train_val, y_train_val)
        y_test_pred = pipe.predict(X_test)
        y_test_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

        t_metrics = evaluate_predictions(y_test, y_test_pred, y_test_proba, class_names)
        t_metrics["cv_f1_macro_mean"] = cv_f1_mean
        t_metrics["cv_f1_macro_std"] = cv_f1_std
        t_metrics["cv_balanced_acc_mean"] = cv_bal_mean
        t_metrics["cv_balanced_acc_std"] = cv_bal_std

        test_results[name] = t_metrics
        trained_pipelines[name] = pipe

    # Model selection strictly from VALIDATION results (never from test set)
    best_name = max(val_results, key=lambda n: val_results[n]["cv_f1_macro_mean"])

    ood_calibration = _fit_ood_calibration(
        df.iloc[train_idx].reset_index(drop=True), y_train_val, class_names
    )
    uncertainty_thresholds = _calibrate_uncertainty_thresholds(
        oof_probas[best_name], y_train_val, class_names
    )

    bundle_id = _compute_bundle_id(df, mode_name, seed, used_ts)

    bundle = {
        "mode": mode_name,
        "model_version": MODEL_VERSION,
        "bundle_id": bundle_id,
        "sklearn_version": sklearn.__version__,
        "models": trained_pipelines,
        "label_encoder": le,
        "feature_columns": feature_columns,
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "has_timeseries_features": used_ts,
        "validation_metrics": val_results,
        "metrics": test_results,
        "test_metrics": test_results,
        "best_model": best_name,
        "selection_criterion": "validation_cv_f1_macro_mean",
        "ood_calibration": ood_calibration,
        "uncertainty_thresholds": uncertainty_thresholds,
        "seed": seed,
        "session_grouped": session_grouped,
        "is_synthetic": bool(is_synthetic),
        "data_source": data_source,
        "label_verification_status": label_verification_status,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "n_train_sessions": int(pd.Series(groups_train_val).nunique()),
        "n_test_sessions": int(pd.Series(groups[test_idx]).nunique()),
    }

    Path(model_out_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out_path)
    return bundle
