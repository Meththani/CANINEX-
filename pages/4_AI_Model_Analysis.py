"""CANINEX — Page 5: AI Model Analysis."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from ml.features import prepare_pipeline_inputs
from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.plotting import (
    plot_feature_importance,
    plot_model_comparison,
    plot_pca,
    plot_val_vs_test_comparison,
)
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — AI Model Analysis",
    page_icon="🤖",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>AI Model Analysis</strong> — Compare candidate classifiers trained with leak-free "
    "session-grouped pipelines, inspect feature contributions, and review OOD calibration.",
    badge_text="SYNTHETIC ML ANALYSIS",
)
warning_banner(GLOBAL_DISCLAIMER)

MODEL_PATH = Path(__file__).parent.parent / "models" / "caninex_model.joblib"
DATA_PATH = Path(__file__).parent.parent / "data" / "caninex_synthetic_dataset.csv"

if not MODEL_PATH.exists():
    st.error("CANINEX model bundle not found. Run `python generate_dataset.py` and `python train_nose.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
val_metrics = bundle.get("validation_metrics", bundle["metrics"])
test_metrics = bundle["metrics"]

st.subheader("1. Model Provenance & Leak-Free Pipeline Configuration")
p1, p2, p3, p4 = st.columns(4)
p1.metric("Bundle ID", bundle.get("bundle_id", "N/A"))
p2.metric("Selected Best Model", bundle["best_model"])
p3.metric("Train/Val Sessions", bundle.get("n_train_sessions", "N/A"))
p4.metric("Untouched Test Sessions", bundle.get("n_test_sessions", "N/A"))

st.caption(
    f"Model Version: v{bundle.get('model_version', '2.0.0')} | "
    f"Selection Criterion: `{bundle.get('selection_criterion', 'validation_cv_f1_macro_mean')}` | "
    f"Genuine Time-Series Features Used: `{bundle.get('has_timeseries_features', False)}` | "
    f"Label Verification: `{bundle.get('label_verification_status', 'SYNTHETIC_ILLUSTRATIVE')}`"
)

st.subheader("2. Model Comparison (Validation vs. Untouched Test)")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_val_vs_test_comparison(val_metrics, test_metrics), width="stretch")
with c2:
    st.plotly_chart(plot_model_comparison(test_metrics), width="stretch")

st.subheader("3. Feature Importance & Channel Contribution")
model_names = list(bundle["models"].keys())
inspect_model = st.selectbox(
    "Inspect Pipeline Feature Contributions",
    model_names,
    index=model_names.index(bundle["best_model"]),
)
pipe = bundle["models"][inspect_model]
preproc = pipe.named_steps["preprocessor"]
clf = pipe.named_steps["classifier"]

try:
    transformed_names = list(preproc.get_feature_names_out())
except Exception:
    transformed_names = list(bundle["feature_columns"])

importances = None
if hasattr(clf, "feature_importances_"):
    importances = clf.feature_importances_
elif hasattr(clf, "coef_"):
    importances = np.mean(np.abs(clf.coef_), axis=0)

if importances is not None and len(importances) == len(transformed_names):
    st.plotly_chart(plot_feature_importance(transformed_names, importances, top_n=18), width="stretch")
else:
    st.info(
        f"`{inspect_model}` uses kernel/histogram transformations without direct linear feature "
        "importances. Switch to `random_forest` or `logistic_regression` above to inspect feature weights."
    )

if DATA_PATH.exists():
    st.subheader("4. Feature-Space Structure (PCA on Synthetic Dataset)")
    df = pd.read_csv(DATA_PATH)
    X_df, num_cols, _, _ = prepare_pipeline_inputs(df, include_timeseries="auto")
    st.plotly_chart(plot_pca(X_df[num_cols].values, df["label"].values), width="stretch")

st.subheader("5. Uncertainty & Out-of-Distribution (OOD) Gate Settings")
thresh = bundle.get("uncertainty_thresholds", {})
ood = bundle.get("ood_calibration", {})
card(
    f"**Calibrated on Validation Data Only (never test set):**<br>"
    f"- Minimum Top-Class Confidence: `{thresh.get('confidence_threshold', 0.55):.3f}`<br>"
    f"- Minimum Top-2 Margin: `{thresh.get('margin_threshold', 0.12):.3f}`<br>"
    f"- Maximum Normalized Entropy: `{thresh.get('entropy_threshold', 0.85):.3f}`<br>"
    f"- OOD Standardized Sensor Distance Threshold: `{ood.get('distance_threshold', 5.0):.3f}`"
)
