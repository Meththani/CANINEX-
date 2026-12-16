"""CANINEX — Page 1: Command Dashboard."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.audit_log import audit_records_dataframe
from utils.constants import APP_PROJECT_TITLE, APP_SUBTITLE, APP_TITLE
from utils.disclaimers import CAPABILITY_LEVELS, GLOBAL_DISCLAIMER, NOT_A_REPLACEMENT
from utils.scenarios import SCENARIOS
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Command Dashboard",
    page_icon="🛡️",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    f"<strong>{APP_PROJECT_TITLE}</strong><br>"
    "Software-only AI research platform exploring electronic-nose pattern recognition "
    "and uncertainty-aware screening as a technological alternative to traditional K9 drug-detection operations.",
    badge_text="SYNTHETIC SIMULATION PROTOTYPE",
)
warning_banner(GLOBAL_DISCLAIMER)

DATA_PATH = Path(__file__).parent / "data" / "caninex_synthetic_dataset.csv"
MODEL_PATH = Path(__file__).parent / "models" / "caninex_model.joblib"

audit_df = audit_records_dataframe()
n_sim_inspections = int(
    (audit_df["analysis_type"] == "SYNTHETIC SIMULATION").sum()
) if not audit_df.empty and "analysis_type" in audit_df.columns else 0
n_possible_matches = int(
    (audit_df["screening_status"] == "POSSIBLE TARGET SIGNATURE MATCH").sum()
) if not audit_df.empty and "screening_status" in audit_df.columns else 0
n_unknown_inc = int(
    audit_df["screening_status"].isin(
        ["UNKNOWN PATTERN", "INCONCLUSIVE RESULT", "POOR-QUALITY MEASUREMENT", "INVALID INPUT"]
    ).sum()
) if not audit_df.empty and "screening_status" in audit_df.columns else 0

n_dataset_rows = 0
quality_counts = {}
dataset_df = None
if DATA_PATH.exists():
    dataset_df = pd.read_csv(DATA_PATH)
    n_dataset_rows = len(dataset_df)
    if "measurement_quality" in dataset_df.columns:
        quality_counts = dataset_df["measurement_quality"].value_counts().to_dict()

st.markdown("### Operational Telemetry Overview (Synthetic Demo)")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Simulated Inspections", n_sim_inspections, help="Logged runs from Police Inspection Simulator")
m2.metric("Synthetic Measurements", f"{n_dataset_rows:,}", help="Rows in caninex_synthetic_dataset.csv")
m3.metric("Possible Sim. Matches", n_possible_matches, help="Simulated target pattern matches (not real drugs)")
m4.metric("Unknown / Inconclusive", n_unknown_inc, help="Conservative uncertainty-gated outcomes")
m5.metric("Screening Scenarios", len(SCENARIOS), help="Airport, Vehicle, Parcel, Storage, Indoor")

if MODEL_PATH.exists():
    bundle = joblib.load(MODEL_PATH)
    best_m = bundle["best_model"]
    best_test = bundle["metrics"][best_m]
    st.caption(
        f"Active Synthetic Model Bundle: `{bundle['bundle_id']}` (v{bundle['model_version']}) · "
        f"Selected Model: `{best_m}` · Untouched Synthetic Test F1 (macro): "
        f"{best_test['f1_macro']:.3f} · Real-world validated detections: **0 (software-only prototype)**"
    )
else:
    st.warning("Synthetic model not trained yet. Run `python generate_dataset.py` then `python train_nose.py`.")

st.markdown("### Project Vision — Moving Beyond Traditional K9 Detection")
v1, v2 = st.columns([3, 2])
with v1:
    card(
        "**Why Explore an Intelligent Alternative to Sniffer Dogs?**<br><br>"
        "Trained drug-detection dogs remain valuable in law enforcement, yet canine teams face "
        "operational constraints: intensive training and ongoing maintenance costs, handler availability, "
        "short active-search shifts due to olfactory fatigue, transport logistics, and exposure to "
        "hazardous environments (hot vehicles, roadside traffic, chemical irritants).<br><br>"
        "**CANINEX** investigates how an 8-channel chemical sensor array paired with leak-free machine "
        "learning, environmental compensation, and conservative out-of-distribution rejection could "
        "eventually support—and in selected controlled tasks replace—biological K9 screening with "
        "portable, repeatable, auditable digital instrumentation."
    )
with v2:
    card(
        "**Three Distinct Capability Levels**<br><br>"
        + CAPABILITY_LEVELS.replace("\n", "<br>")
    )

st.markdown("### Available Law-Enforcement Screening Scenarios")
sc_cols = st.columns(5)
for idx, (key, sc) in enumerate(SCENARIOS.items()):
    with sc_cols[idx]:
        card(
            f"**{sc.code}**<br>**{sc.name}**<br>"
            f"<span class='caninex-muted'>{sc.short_label}</span><br><br>"
            f"<span style='font-size:0.82rem;'>{sc.description}</span>"
        )

st.markdown("### Synthetic Dataset Quality & Recent Inspection History")
q_col, h_col = st.columns([2, 3])
with q_col:
    if quality_counts:
        q_df = pd.DataFrame(
            {"Quality": list(quality_counts.keys()), "Samples": list(quality_counts.values())}
        )
        fig = px.bar(
            q_df,
            x="Quality",
            y="Samples",
            color="Quality",
            template="plotly_dark",
            title="Synthetic Dataset Measurement Quality",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(10,22,48,0.45)",
            showlegend=False,
            height=300,
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Generate the synthetic dataset (`python generate_dataset.py`) to inspect quality statistics.")

with h_col:
    if not audit_df.empty:
        st.markdown("**Recent Local Screening Records (Non-PII, Sample Reference IDs Only)**")
        display_cols = [
            c
            for c in [
                "reference_id",
                "timestamp_utc",
                "scenario_name",
                "analysis_type",
                "screening_status",
                "confidence_pct",
                "measurement_quality",
            ]
            if c in audit_df.columns
        ]
        st.dataframe(audit_df[display_cols].tail(8).iloc[::-1], width="stretch", height=260)
    else:
        st.info(
            "No simulated inspections logged in this session yet. Open **Police Inspection Simulator** "
            "in the sidebar and press **START SCREENING** to generate an auditable synthetic screening record."
        )

warning_banner(NOT_A_REPLACEMENT)
