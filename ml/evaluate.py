"""
Comprehensive evaluation metrics for CANINEX screening models.

Includes accuracy, balanced accuracy, macro precision/recall/F1, per-class
sensitivity/specificity/FPR/FNR, confusion matrices, ROC-AUC, Precision-Recall
analysis, and law-enforcement false-positive risk analysis.

Operates on synthetic or user-supplied experimental evaluation sets only;
never represents validated real-world drug-detection accuracy.
"""
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from utils.constants import BASELINE_CLASSES, TARGET_CLASSES


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 60):
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def evaluate_predictions(
    y_true,
    y_pred,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute complete classification, error-rate, ROC, and PR metrics."""
    n_classes = len(class_names)
    labels_idx = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    per_class_p, per_class_r, per_class_f1, per_class_support = (
        precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0, labels=labels_idx
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    total = int(cm.sum())

    per_class: Dict[str, Dict[str, Any]] = {}
    specificities: List[float] = []
    fprs: List[float] = []
    fnrs: List[float] = []

    for i, cls in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)

        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        specificities.append(specificity)
        fprs.append(fpr)
        fnrs.append(fnr)

        per_class[cls] = {
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "fpr": fpr,
            "fnr": fnr,
            "f1": float(per_class_f1[i]),
            "support": int(per_class_support[i]),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }

    # False-positive / false-negative operational screening summary
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    target_indices = {i for i, c in enumerate(class_names) if c in TARGET_CLASSES}
    baseline_indices = {i for i, c in enumerate(class_names) if c in BASELINE_CLASSES}

    non_target_mask = np.isin(y_true_arr, list(baseline_indices))
    pred_target_mask = np.isin(y_pred_arr, list(target_indices))
    target_mask = np.isin(y_true_arr, list(target_indices))

    if non_target_mask.any():
        baseline_false_alarm_rate = float(np.mean(pred_target_mask[non_target_mask]))
        baseline_false_alarm_count = int(np.sum(pred_target_mask[non_target_mask]))
        baseline_total = int(np.sum(non_target_mask))
    else:
        baseline_false_alarm_rate = 0.0
        baseline_false_alarm_count = 0
        baseline_total = 0

    if target_mask.any():
        pred_baseline_mask = np.isin(y_pred_arr, list(baseline_indices))
        target_miss_to_baseline_rate = float(np.mean(pred_baseline_mask[target_mask]))
    else:
        target_miss_to_baseline_rate = 0.0

    roc_auc_macro: Optional[float] = None
    ap_macro: Optional[float] = None
    roc_curves: Dict[str, Dict[str, Any]] = {}
    pr_curves: Dict[str, Dict[str, Any]] = {}

    if y_proba is not None and len(np.unique(y_true_arr)) >= 2:
        try:
            roc_auc_macro = float(
                roc_auc_score(
                    y_true_arr,
                    y_proba,
                    multi_class="ovr",
                    average="macro",
                    labels=labels_idx,
                )
            )
        except ValueError:
            roc_auc_macro = None

        y_bin = label_binarize(y_true_arr, classes=labels_idx)
        if y_bin.shape[1] == 1 and n_classes == 2:
            y_bin = np.hstack([1 - y_bin, y_bin])

        ap_scores: List[float] = []
        for i, cls in enumerate(class_names):
            if y_bin[:, i].sum() > 0 and (1 - y_bin[:, i]).sum() > 0:
                fpr_arr, tpr_arr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                cls_auc = float(roc_auc_score(y_bin[:, i], y_proba[:, i]))
                fx, ty = _downsample_curve(fpr_arr, tpr_arr)
                roc_curves[cls] = {"fpr": fx, "tpr": ty, "auc": round(cls_auc, 4)}

                prec_arr, rec_arr, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
                cls_ap = float(average_precision_score(y_bin[:, i], y_proba[:, i]))
                ap_scores.append(cls_ap)
                rx, py = _downsample_curve(rec_arr[::-1], prec_arr[::-1])
                pr_curves[cls] = {"recall": rx, "precision": py, "ap": round(cls_ap, 4)}

        if ap_scores:
            ap_macro = float(np.mean(ap_scores))

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_macro": float(precision_m),
        "recall_macro": float(recall_m),
        "sensitivity_macro": float(recall_m),
        "specificity_macro": float(np.mean(specificities)) if specificities else 0.0,
        "fpr_macro": float(np.mean(fprs)) if fprs else 0.0,
        "fnr_macro": float(np.mean(fnrs)) if fnrs else 0.0,
        "f1_macro": float(f1_m),
        "roc_auc_macro": roc_auc_macro,
        "average_precision_macro": ap_macro,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
        "per_class": per_class,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "false_positive_analysis": {
            "baseline_false_alarm_rate": baseline_false_alarm_rate,
            "baseline_false_alarm_count": baseline_false_alarm_count,
            "baseline_total": baseline_total,
            "target_miss_to_baseline_rate": target_miss_to_baseline_rate,
        },
    }
