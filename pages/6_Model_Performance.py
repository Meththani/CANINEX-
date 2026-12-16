"""CANINEX — Page 7: Model Performance."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.plotting import (
    plot_confusion_matrix,
    plot_fpr_fnr_bars,
    plot_pr_curves,
    plot_roc_curves,
    plot_val_vs_test_comparison,
)
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Model Performance",
    page_icon="📊",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Model Performance & Forensic Error Analysis</strong> — Detailed evaluation on the "
    "session-grouped validation folds and untouched synthetic holdout test set, including "
    "false-positive / false-negative rates, specificity, sensitivity, ROC, and Precision-Recall curves.",
    badge_text="SYNTHETIC EVALUATION METRICS",
)
warning_banner(GLOBAL_DISCLAIMER)

MODEL_PATH = Path(__file__).parent.parent / "models" / "caninex_model.joblib"
if not MODEL_PATH.exists():
    st.error("CANINEX model bundle not found. Run `python generate_dataset.py` and `python train_nose.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
val_metrics = bundle.get("validation_metrics", bundle["metrics"])
test_metrics = bundle["metrics"]
best = bundle["best_model"]

card(
    f"**Model Selection Audit:** `{best}` was selected using **validation-only grouped CV F1-macro** "
    f"(`{val_metrics[best]['cv_f1_macro_mean']:.3f} ± {val_metrics[best]['cv_f1_macro_std']:.3f}`) "
    f"before evaluating once on the untouched test split ({bundle['n_test']} rows across "
    f"{bundle.get('n_test_sessions', 'N/A')} unseen sessions)."
)

st.subheader("1. Validation vs. Untouched Test Summary")
summary_rows = []
for name, tm in test_metrics.items():
    vm = val_metrics[name]
    fp_info = tm.get("false_positive_analysis", {})
    summary_rows.append(
        {
            "model": name,
            "val_cv_f1": round(vm["cv_f1_macro_mean"], 3),
            "val_cv_bal_acc": round(vm.get("cv_balanced_acc_mean", 0.0), 3),
            "test_accuracy": round(tm["accuracy"], 3),
            "test_balanced_acc": round(tm.get("balanced_accuracy", tm["accuracy"]), 3),
            "test_precision": round(tm["precision_macro"], 3),
            "test_sensitivity": round(tm.get("sensitivity_macro", tm["recall_macro"]), 3),
            "test_specificity": round(tm.get("specificity_macro", 0.0), 3),
            "test_f1_macro": round(tm["f1_macro"], 3),
            "test_fpr_macro": round(tm.get("fpr_macro", 0.0), 4),
            "test_fnr_macro": round(tm.get("fnr_macro", 0.0), 4),
            "roc_auc": round(tm["roc_auc_macro"], 3) if tm.get("roc_auc_macro") is not None else None,
            "avg_precision": round(tm["average_precision_macro"], 3) if tm.get("average_precision_macro") is not None else None,
            "baseline_false_alarm_rate": round(fp_info.get("baseline_false_alarm_rate", 0.0), 4),
        }
    )
st.dataframe(pd.DataFrame(summary_rows).set_index("model"), width="stretch")

st.plotly_chart(plot_val_vs_test_comparison(val_metrics, test_metrics), width="stretch")

model_names = list(test_metrics.keys())
selected = st.selectbox("Inspect Detailed Metrics for Model", model_names, index=model_names.index(best))
m = test_metrics[selected]
fp_summary = m.get("false_positive_analysis", {})

st.subheader("2. False-Positive & Law-Enforcement Risk Metrics (Untouched Synthetic Test)")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Balanced Accuracy", f"{m.get('balanced_accuracy', m['accuracy']) * 100:.1f}%")
k2.metric("Macro Specificity", f"{m.get('specificity_macro', 0.0) * 100:.1f}%")
k3.metric("Macro FPR", f"{m.get('fpr_macro', 0.0) * 100:.2f}%")
k4.metric("Macro FNR", f"{m.get('fnr_macro', 0.0) * 100:.2f}%")
k5.metric(
    "Baseline False Alarm Rate",
    f"{fp_summary.get('baseline_false_alarm_rate', 0.0) * 100:.2f}%",
    help="Rate at which clean_air or tobacco_like samples are misclassified as target classes",
)

c_cm, c_err = st.columns(2)
with c_cm:
    st.plotly_chart(plot_confusion_matrix(np.array(m["confusion_matrix"]), m["class_names"]), width="stretch")
with c_err:
    st.plotly_chart(plot_fpr_fnr_bars(m["per_class"]), width="stretch")

st.subheader("3. Per-Class Forensic Metrics")
per_df = pd.DataFrame(m["per_class"]).T
st.dataframe(per_df.round(4), width="stretch")

st.subheader("4. ROC & Precision-Recall Analysis")
r1, r2 = st.columns(2)
with r1:
    if m.get("roc_curves"):
        st.plotly_chart(plot_roc_curves(m["roc_curves"]), width="stretch")
    else:
        st.info("ROC curve data unavailable for this model.")
with r2:
    if m.get("pr_curves"):
        st.plotly_chart(plot_pr_curves(m["pr_curves"]), width="stretch")
    else:
        st.info("Precision-Recall curve data unavailable for this model.")

st.caption(
    "All metrics above reflect performance on synthetic mathematical patterns only. "
    "They are not evidence of real-world chemical detection accuracy."
)
