"""CANINEX — Page 2: Police Inspection Simulator."""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import joblib
import numpy as np
import streamlit as st

from ml.classify import classify_sample
from simulator.profiles import CLASSES, SENSOR_NAMES
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_sensor_timeseries,
)
from utils.audit_log import append_audit_record, load_audit_records, next_reference_id
from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.plotting import plot_probability_bar, plot_radar, plot_timeseries
from utils.reporting import build_screening_report_dict, render_screening_report_card
from utils.scenarios import SCENARIO_KEYS, SCENARIOS
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Police Inspection Simulator",
    page_icon="🚔",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Police Inspection Simulator</strong> — Run controlled synthetic screening passes across five "
    "law-enforcement deployment scenarios (Airport, Vehicle, Parcel, Storage Facility, Indoor).",
    badge_text="SYNTHETIC SIMULATION",
)
warning_banner(GLOBAL_DISCLAIMER)

MODEL_PATH = Path(__file__).parent.parent / "models" / "caninex_model.joblib"
if not MODEL_PATH.exists():
    st.error("CANINEX model bundle not found. Run `python generate_dataset.py` and `python train_nose.py` first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)

st.sidebar.header("Inspection Scenario & Controls")
scenario_key = st.sidebar.selectbox(
    "Select Law-Enforcement Scenario",
    SCENARIO_KEYS,
    format_func=lambda k: f"{SCENARIOS[k].code}: {SCENARIOS[k].name}",
)
scenario = SCENARIOS[scenario_key]
environment = st.sidebar.selectbox("Deployment Sub-Environment", scenario.environments)

target_label = st.sidebar.selectbox(
    "Simulated Source Pattern (Synthetic)",
    CLASSES,
    index=2,
    help="Select an invented synthetic waveform profile to simulate.",
)
humidity = st.sidebar.slider(
    "Ambient Humidity (%)",
    5.0,
    98.0,
    float(scenario.default_humidity),
    step=1.0,
)
temperature = st.sidebar.slider(
    "Ambient Temperature (°C)",
    -5.0,
    45.0,
    float(scenario.default_temperature),
    step=0.5,
)
background_interference = st.sidebar.slider(
    "Background VOC Interference",
    0.0,
    1.0,
    float(scenario.default_interference),
    step=0.02,
)
sensor_drift = st.sidebar.slider("Sensor Baseline Drift", 0.0, 1.0, 0.12, step=0.02)
noise_intensity = st.sidebar.slider(
    "Measurement Noise",
    0.0,
    1.0,
    float(scenario.default_noise),
    step=0.02,
)
sample_strength = st.sidebar.slider("Simulated Concentration / Strength", 0.1, 2.0, 1.0, step=0.05)
duration_s = st.sidebar.slider("Sampling Duration (s)", 4.0, 25.0, float(scenario.default_duration_s), step=1.0)

with st.sidebar.expander("Fault / Edge-Case Injection (Optional)"):
    malfunction_idx = st.multiselect(
        "Simulated Malfunctioning Channels",
        options=list(range(8)),
        format_func=lambda i: SENSOR_NAMES[i],
    )
    missing_idx = st.multiselect(
        "Simulated Missing Readings (NaN)",
        options=list(range(8)),
        format_func=lambda i: SENSOR_NAMES[i],
    )
    inconsistency = st.slider("Signal Inconsistency / Spikes", 0.0, 1.0, 0.0, step=0.05)

model_names = list(bundle["models"].keys())
model_choice = st.sidebar.selectbox(
    "Classification Model",
    model_names,
    index=model_names.index(bundle["best_model"]),
)

c_info, c_action = st.columns([3, 1])
with c_info:
    card(
        f"**{scenario.code} — {scenario.name}** (`{environment}`)<br>"
        f"{scenario.description}<br><br>"
        f"**K9-Alternative Operational Context:** {scenario.k9_alternative_rationale}<br>"
        f"<span class='caninex-muted'>Simulated Ambient Interferents: {scenario.interference_sources}</span>"
    )
with c_action:
    st.markdown("<br>", unsafe_allow_html=True)
    start_btn = st.button("▶ START SCREENING", type="primary", width="stretch")

if start_btn:
    with st.status("Running synthetic 8-channel CANINEX screening pass...", expanded=True) as status_box:
        st.write(f"1. Sampling simulated headspace in `{environment}` ({duration_s:.0f}s window)...")
        env = EnvironmentParams(
            humidity=humidity,
            temperature=temperature,
            background_interference=background_interference,
            sensor_drift=sensor_drift,
            noise_intensity=noise_intensity,
            sample_strength=sample_strength,
            duration_s=duration_s,
            malfunction_channels=tuple(malfunction_idx),
            missing_channels=tuple(missing_idx),
            inconsistency_factor=inconsistency,
        )
        rng = np.random.default_rng()
        t, readings = simulate_sensor_timeseries(target_label, env, rng=rng)
        time.sleep(0.05)

        st.write("2. Extracting waveform features & auditing sensor signal quality...")
        feats = extract_features(readings)
        ts_feats = extract_timeseries_features(t, readings)
        quality = assess_measurement_quality(readings, env)

        st.write("3. Running uncertainty-gated AI classification & OOD check...")
        sample_row = {f"sensor_{i + 1}": float(feats[i]) for i in range(8)}
        sample_row.update(
            {
                "humidity": humidity,
                "temperature": temperature,
                "duration_s": duration_s,
                "environment": environment,
                "scenario": scenario_key,
            }
        )
        sample_row.update(ts_feats)

        result = classify_sample(
            bundle,
            sample_row,
            model_name=model_choice,
            measurement_quality=quality["quality_label"],
        )
        status_box.update(label="Synthetic screening pass complete.", state="complete", expanded=False)

    existing = load_audit_records()
    ref_id = next_reference_id(len(existing), "SYNTHETIC SIMULATION")
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    env_summary = {
        "temperature": temperature,
        "humidity": humidity,
        "background_interference": background_interference,
        "sensor_drift": sensor_drift,
        "noise_intensity": noise_intensity,
        "duration_s": duration_s,
    }
    report = build_screening_report_dict(
        reference_id=ref_id,
        scenario_name=scenario.name,
        environment=environment,
        timestamp_utc=ts_utc,
        result=result,
        env_summary=env_summary,
        analysis_type="SYNTHETIC SIMULATION",
    )
    st.session_state["latest_screening_report"] = report
    st.session_state["latest_screening_result"] = result

    append_audit_record(
        {
            "reference_id": ref_id,
            "timestamp_utc": ts_utc,
            "scenario_key": scenario_key,
            "scenario_name": scenario.name,
            "environment": environment,
            "analysis_type": "SYNTHETIC SIMULATION",
            "simulated_source": target_label,
            "screening_status": result["screening_status"],
            "reference_class_display": result["reference_class_display"],
            "confidence_pct": round(result["confidence"] * 100.0, 1),
            "measurement_quality": result["measurement_quality"],
            "model_used": result["model_used"],
            "temperature": temperature,
            "humidity": humidity,
        }
    )

    st.markdown("### 1. Screening Decision & Formal Report (SYNTHETIC SIMULATION)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Screening Status", result["screening_status"])
    m2.metric("Model Confidence (Illustrative)", f"{result['confidence'] * 100:.1f}%")
    m3.metric("Measurement Quality", f"{quality['quality_label']} ({quality['quality_score']:.2f})")
    m4.metric("OOD Distance", f"{result['ood_score']:.2f}" if result["ood_score"] is not None else "N/A")

    render_screening_report_card(report)

    st.markdown("### 2. Simulated Sensor Telemetry & Pattern Scores")
    g1, g2 = st.columns([3, 2])
    with g1:
        st.plotly_chart(plot_timeseries(t, readings), width="stretch")
    with g2:
        st.plotly_chart(plot_radar(feats, label=target_label), width="stretch")

    conf_thresh = bundle.get("uncertainty_thresholds", {}).get("confidence_threshold", 0.55)
    st.plotly_chart(
        plot_probability_bar(result["class_probabilities"], confidence_threshold=conf_thresh),
        width="stretch",
    )
else:
    st.info(
        "Configure the law-enforcement scenario and environmental parameters in the sidebar, "
        "then click **START SCREENING** to execute a synthetic screening simulation."
    )
