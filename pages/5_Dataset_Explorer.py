"""CANINEX — Page 6: Dataset Explorer (Synthetic + External Experimental CSV)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from ml.classify import classify_sample
from ml.features import SENSOR_COLS, prepare_pipeline_inputs
from utils.constants import APP_TITLE
from utils.dataset_manager import (
    check_model_compatibility,
    load_uploaded_csv,
    sanitize_filename,
    validate_external_dataset,
)
from utils.disclaimers import EXTERNAL_DATA_DISCLAIMER, GLOBAL_DISCLAIMER
from utils.plotting import plot_environment_variation, plot_pca
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Dataset Explorer",
    page_icon="🗂️",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Dataset Explorer & External Data Gateway</strong> — Inspect the reproducible CANINEX "
    "synthetic dataset or safely validate externally supplied experimental sensor CSV files.",
    badge_text="DATA PROVENANCE & VALIDATION",
)
warning_banner(GLOBAL_DISCLAIMER)

DATA_PATH = Path(__file__).parent.parent / "data" / "caninex_synthetic_dataset.csv"
MODEL_PATH = Path(__file__).parent.parent / "models" / "caninex_model.joblib"

tab_syn, tab_ext = st.tabs(
    [
        "1. Synthetic Demonstration Dataset (is_synthetic=True)",
        "2. External Experimental CSV Import (UNVERIFIED_EXTERNAL)",
    ]
)

with tab_syn:
    if not DATA_PATH.exists():
        st.error("Synthetic dataset not found. Run `python generate_dataset.py` first.")
    else:
        df = pd.read_csv(DATA_PATH)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Synthetic Rows", len(df))
        m2.metric("Scenarios", df["scenario"].nunique() if "scenario" in df.columns else 1)
        m3.metric("Sessions", df["session_id"].nunique() if "session_id" in df.columns else 1)
        m4.metric("Classes", df["label"].nunique())

        card(
            f"**Provenance:** `{df['data_source'].iloc[0] if 'data_source' in df.columns else 'CANINEX Simulator'}` · "
            f"**Experiment ID:** `{df['experiment_id'].iloc[0] if 'experiment_id' in df.columns else 'N/A'}` · "
            f"**Synthetic Indicator:** `is_synthetic={bool(df['is_synthetic'].all())}`"
        )

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            scen_opts = ["All"] + sorted(df["scenario"].unique().tolist()) if "scenario" in df.columns else ["All"]
            sel_scen = st.selectbox("Filter by Scenario", scen_opts)
        with f2:
            cls_opts = ["All"] + sorted(df["label"].unique().tolist())
            sel_cls = st.selectbox("Filter by Class", cls_opts)
        with f3:
            qual_opts = ["All"] + sorted(df["measurement_quality"].unique().tolist()) if "measurement_quality" in df.columns else ["All"]
            sel_qual = st.selectbox("Filter by Quality", qual_opts)
        with f4:
            search_id = st.text_input("Search Sample ID", placeholder="e.g. CNX-SYN-S000")

        filtered = df.copy()
        if sel_scen != "All" and "scenario" in filtered.columns:
            filtered = filtered[filtered["scenario"] == sel_scen]
        if sel_cls != "All":
            filtered = filtered[filtered["label"] == sel_cls]
        if sel_qual != "All" and "measurement_quality" in filtered.columns:
            filtered = filtered[filtered["measurement_quality"] == sel_qual]
        if search_id.strip():
            filtered = filtered[filtered["sample_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)]

        st.write(f"Showing **{len(filtered)}** of {len(df)} synthetic records.")
        preview_cols = [
            c
            for c in [
                "sample_id",
                "scenario",
                "session_id",
                "environment",
                "temperature",
                "humidity",
                "measurement_quality",
                "label",
                "is_synthetic",
            ]
            + SENSOR_COLS
            if c in filtered.columns
        ]
        st.dataframe(filtered[preview_cols].head(250), width="stretch")

        c_left, c_right = st.columns(2)
        with c_left:
            fig_hist = px.histogram(
                filtered,
                x="label",
                color="label",
                template="plotly_dark",
                title="Filtered Synthetic Class Distribution",
            )
            fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,22,48,0.45)")
            fig_hist.update_xaxes(tickangle=20)
            st.plotly_chart(fig_hist, width="stretch")
        with c_right:
            if len(filtered) >= 5:
                X_df, num_cols, _, _ = prepare_pipeline_inputs(filtered, include_timeseries="auto")
                st.plotly_chart(plot_pca(X_df[num_cols].values, filtered["label"].values), width="stretch")

        sensor_col = st.selectbox("Inspect Channel Across Scenarios", SENSOR_COLS)
        st.plotly_chart(plot_environment_variation(filtered, sensor_col), width="stretch")

with tab_ext:
    warning_banner(EXTERNAL_DATA_DISCLAIMER)
    st.markdown(
        "Upload a CSV containing experimental sensor measurements (`sensor_1`..`sensor_8`, optional "
        "`temperature`, `humidity`, `environment`, `scenario`, `session_id`, `label`). "
        "Uploaded files are validated in memory, never assumed to be scientifically verified, and "
        "kept strictly isolated from synthetic reference baselines."
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        source_name = st.text_input("Data Source / Lab Name", value="External Research Upload")
    with p2:
        instrument_type = st.text_input("Instrument / Sensor Array", value="Unspecified 8-channel array")
    with p3:
        reference_method = st.text_input("Ground-Truth Reference Method", value="Unverified / User-provided")

    uploaded = st.file_uploader("Upload Experimental CSV (max 25 MB)", type=["csv"])
    if uploaded is not None:
        safe_name = sanitize_filename(uploaded.name)
        ext_df, parse_errors = load_uploaded_csv(uploaded.getvalue(), safe_name)
        if parse_errors:
            for err in parse_errors:
                st.error(err)
        elif ext_df is not None:
            report = validate_external_dataset(
                ext_df,
                provenance={
                    "source_name": source_name,
                    "instrument_type": instrument_type,
                    "reference_method": reference_method,
                    "filename": safe_name,
                },
            )
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Data Quality Grade", report["quality_grade"])
            r2.metric("Rows × Columns", f"{report['n_rows']} × {report['n_cols']}")
            r3.metric("Missing Cells", f"{report['total_missing_cells']} ({report['missing_percentage']}%)")
            r4.metric("Label Status", "UNVERIFIED_EXTERNAL")

            for err in report["errors"]:
                st.error(err)
            for warn in report["warnings"]:
                st.warning(warn)

            st.subheader("External Dataset Preview (Unverified)")
            st.dataframe(ext_df.head(100), width="stretch")

            if report["class_distribution"]:
                dist_df = pd.DataFrame(
                    {
                        "label": list(report["class_distribution"].keys()),
                        "count": list(report["class_distribution"].values()),
                    }
                )
                st.plotly_chart(
                    px.bar(
                        dist_df,
                        x="label",
                        y="count",
                        template="plotly_dark",
                        title="External Label Distribution (UNVERIFIED USER LABELS)",
                    ),
                    width="stretch",
                )

            if MODEL_PATH.exists():
                bundle = joblib.load(MODEL_PATH)
                compat = check_model_compatibility(ext_df, bundle)
                st.subheader("Compatibility Check with CANINEX Synthetic Baseline")
                card(
                    f"- **Can score rows against synthetic bundle:** `{compat['can_score_against_bundle']}`<br>"
                    f"- **Can train isolated experimental model:** `{compat['can_train_separate_experimental_model']}`<br>"
                    f"- **Time-series note:** {compat['timeseries_compatibility_note']}<br>"
                    f"- **Shared class names:** `{compat['shared_classes']}`<br>"
                    f"- **Unseen external labels:** `{compat['unseen_external_classes']}`"
                )

                if compat["can_score_against_bundle"] and st.button(
                    "Run Conservative Pattern Check on First 25 Rows (Unverified External Data)"
                ):
                    rows_out = []
                    for idx, row in ext_df.head(25).iterrows():
                        res = classify_sample(bundle, row.to_dict())
                        rows_out.append(
                            {
                                "row_index": idx,
                                "sample_id": row.get("sample_id", f"EXT-{idx}"),
                                "user_label_unverified": row.get("label", "N/A"),
                                "screening_status": res["screening_status"],
                                "reference_match": res["reference_class_display"],
                                "confidence_pct": round(res["confidence"] * 100.0, 1),
                                "is_ood": res["is_ood"],
                            }
                        )
                    st.dataframe(pd.DataFrame(rows_out), width="stretch")
