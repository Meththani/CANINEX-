"""CANINEX — Page 4: Screening Results."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import joblib
import numpy as np
import streamlit as st

from ml.classify import classify_sample
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_sensor_timeseries,
)
from utils.audit_log import load_audit_records
from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.reporting import (
    build_screening_report_dict,
    format_report_text,
    render_screening_report_card,
)
from utils.scenarios import SCENARIOS
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Screening Results",
    page_icon="📋",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>CANINEX Screening Reports</strong> — Formal non-forensic screening reports generated from "
    "actual model outputs, signal-quality checks, and conservative uncertainty thresholds.",
    badge_text="SYNTHETIC SCREENING REPORT",
)
warning_banner(GLOBAL_DISCLAIMER)

report = st.session_state.get("latest_screening_report")
records = load_audit_records()

MODEL_PATH = Path(__file__).parent.parent / "models" / "caninex_model.joblib"

if report is None and records:
    latest = records[-1]
    report = {
        "report_header": "CANINEX — SCREENING REPORT",
        "inspection_reference": latest.get("reference_id", "CNX-DEMO-2026-001"),
        "scenario": latest.get("scenario_name", "Airport Inspection"),
        "environment": latest.get("environment", "airport_baggage_carousel"),
        "date_time_utc": latest.get("timestamp_utc", "N/A"),
        "analysis_type": latest.get("analysis_type", "SYNTHETIC SIMULATION"),
        "screening_status": latest.get("screening_status", "INCONCLUSIVE RESULT"),
        "reference_class": latest.get("reference_class_display", "Simulated Pattern"),
        "raw_reference_key": latest.get("simulated_source"),
        "model_confidence_pct": latest.get("confidence_pct", 0.0),
        "margin_pct": 0.0,
        "normalized_entropy": 0.0,
        "ood_score": None,
        "ood_threshold": None,
        "measurement_quality": latest.get("measurement_quality", "Acceptable"),
        "model_used": latest.get("model_used", "caninex"),
        "bundle_id": "Logged Record",
        "uncertainty_reasons": [],
        "environmental_conditions": {
            "temperature": latest.get("temperature", "n/a"),
            "humidity": latest.get("humidity", "n/a"),
        },
        "important_notice": (
            "This is a synthetic software demonstration. It does not establish the presence "
            "of a real controlled substance, does not establish consumption or impairment in "
            "any person, and must not be used as forensic evidence or as the basis for arrest, "
            "search, or legal action."
        ),
    }

if report is None and MODEL_PATH.exists():
    # Generate a real live model-backed sample report (never hardcoded probabilities)
    bundle = joblib.load(MODEL_PATH)
    sc = SCENARIOS["airport_luggage"]
    env = EnvironmentParams(
        humidity=sc.default_humidity,
        temperature=sc.default_temperature,
        background_interference=sc.default_interference,
        noise_intensity=sc.default_noise,
        duration_s=sc.default_duration_s,
    )
    t, readings = simulate_sensor_timeseries("cannabis_like", env, rng=np.random.default_rng(42))
    feats = extract_features(readings)
    ts_feats = extract_timeseries_features(t, readings)
    quality = assess_measurement_quality(readings, env)
    row = {f"sensor_{i + 1}": float(feats[i]) for i in range(8)}
    row.update(
        {
            "humidity": env.humidity,
            "temperature": env.temperature,
            "duration_s": env.duration_s,
            "environment": sc.environments[0],
            "scenario": sc.key,
        }
    )
    row.update(ts_feats)
    res = classify_sample(bundle, row, measurement_quality=quality["quality_label"])
    report = build_screening_report_dict(
        reference_id="DEMO-2026-001",
        scenario_name=sc.name,
        environment=sc.environments[0],
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        result=res,
        env_summary={
            "temperature": env.temperature,
            "humidity": env.humidity,
            "background_interference": env.background_interference,
            "sensor_drift": env.sensor_drift,
            "noise_intensity": env.noise_intensity,
            "duration_s": env.duration_s,
        },
        analysis_type="SYNTHETIC SIMULATION",
    )

if report is not None:
    render_screening_report_card(report)

    st.markdown("### Export Screening Report")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Report (TXT)",
            data=format_report_text(report),
            file_name=f"{report['inspection_reference']}_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d2:
        st.download_button(
            "Download Report (JSON)",
            data=json.dumps(report, indent=2),
            file_name=f"{report['inspection_reference']}_report.json",
            mime="application/json",
            width="stretch",
        )
else:
    st.info("No screening reports available yet. Run a simulation in **Police Inspection Simulator**.")

card(
    "**Interpretation Standard:** CANINEX reports are screening-support prototypes generated from synthetic "
    "or unverified experimental inputs. Model confidence percentages are illustrative classifier scores — "
    "never the probability that a substance is genuinely a drug or that a person consumed a substance."
)
