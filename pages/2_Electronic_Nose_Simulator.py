"""CANINEX — Page 3: Electronic Nose Simulator."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from simulator.profiles import CHANNEL_ARCHETYPES, CLASSES, SENSOR_NAMES
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_repeat_measurements,
    simulate_sensor_timeseries,
)
from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.plotting import (
    plot_individual_channels,
    plot_radar,
    plot_repeat_envelope,
    plot_timeseries,
)
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Electronic Nose Simulator",
    page_icon="🧫",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Virtual 8-Channel Electronic Nose Simulator</strong> — Inspect individual channel response "
    "curves, environmental drift, noise, sensor malfunctions, missing readings, and repeat-measurement stability.",
    badge_text="SYNTHETIC WAVEFORM LAB",
)
warning_banner(GLOBAL_DISCLAIMER)

st.sidebar.header("Sensor Array Parameters")
label = st.sidebar.selectbox("Synthetic Class Profile", CLASSES, index=2)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 45.0, step=1.0)
temperature = st.sidebar.slider("Temperature (°C)", -10.0, 50.0, 22.0, step=0.5)
duration_s = st.sidebar.slider("Measurement Duration (s)", 3.0, 30.0, 12.0, step=1.0)
sample_strength = st.sidebar.slider("Sample Exposure Strength", 0.1, 2.0, 1.0, step=0.05)
noise_intensity = st.sidebar.slider("Measurement Noise", 0.0, 1.0, 0.10, step=0.02)
sensor_drift = st.sidebar.slider("Sensor Drift", 0.0, 1.0, 0.10, step=0.02)
background_interference = st.sidebar.slider("Background Interference", 0.0, 1.0, 0.12, step=0.02)
inconsistency_factor = st.sidebar.slider("Inconsistency / Transient Spikes", 0.0, 1.0, 0.0, step=0.05)

malfunction_idx = st.sidebar.multiselect(
    "Simulate Sensor Malfunction",
    options=list(range(8)),
    format_func=lambda i: SENSOR_NAMES[i],
)
missing_idx = st.sidebar.multiselect(
    "Simulate Missing Readings (NaN)",
    options=list(range(8)),
    format_func=lambda i: SENSOR_NAMES[i],
)
n_repeats = st.sidebar.slider("Repeat Measurements", 1, 5, 3)
seed_val = st.sidebar.number_input("Simulation Seed (0 = random)", min_value=0, max_value=99999, value=42)

if st.sidebar.button("🔄 Run / Repeat Simulation", width="stretch"):
    st.session_state["enose_run_counter"] = st.session_state.get("enose_run_counter", 0) + 1

run_idx = st.session_state.get("enose_run_counter", 0)
eff_seed = None if seed_val == 0 else int(seed_val) + int(run_idx)
rng = np.random.default_rng(eff_seed)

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
    inconsistency_factor=inconsistency_factor,
)

t, readings = simulate_sensor_timeseries(label, env, rng=rng)
feats = extract_features(readings)
ts_feats = extract_timeseries_features(t, readings)
quality = assess_measurement_quality(readings, env)

q1, q2, q3, q4 = st.columns(4)
q1.metric("Signal Quality Grade", quality["quality_label"])
q2.metric("Quality Score", f"{quality['quality_score']:.2f}")
q3.metric("Missing Channels", len(quality["missing_channels"]))
q4.metric("Suspected Faults", len(quality["malfunctioning_channels"]))

if quality["issues"]:
    warning_banner("<strong>Quality Diagnostics:</strong> " + " | ".join(quality["issues"]))

st.subheader("1. Combined & Fingerprint View (SYNTHETIC)")
c1, c2 = st.columns([3, 2])
with c1:
    st.plotly_chart(plot_timeseries(t, readings), width="stretch")
with c2:
    st.plotly_chart(plot_radar(feats, label=label), width="stretch")

st.subheader("2. Individual 8-Channel Response Curves (SYNTHETIC)")
st.plotly_chart(plot_individual_channels(t, readings), width="stretch")

if n_repeats >= 2:
    st.subheader(f"3. Repeatability Analysis ({n_repeats} Repeat Simulations)")
    rep = simulate_repeat_measurements(label, env, n_repeats=n_repeats, seed=eff_seed)
    r1, r2 = st.columns([3, 1])
    with r1:
        st.plotly_chart(plot_repeat_envelope(rep["t"], rep["mean_curve"], rep["std_curve"]), width="stretch")
    with r2:
        st.metric("Repeatability CV", f"{rep['repeatability_cv']:.3f}")
        st.metric("Consistency", "Consistent" if rep["is_consistent"] else "Inconsistent")
        rep_df = pd.DataFrame(
            {
                "Channel": SENSOR_NAMES,
                "Mean Peak": np.round(rep["feature_mean"], 4),
                "Std Dev": np.round(rep["feature_std"], 4),
            }
        )
        st.dataframe(rep_df, width="stretch", height=290)

st.subheader("4. Extracted Genuine Time-Series Summary (SYNTHETIC)")
arch_df = pd.DataFrame(CHANNEL_ARCHETYPES)
arch_df["peak_response"] = [round(float(v), 4) if not np.isnan(v) else None for v in feats]
arch_df["auc"] = [ts_feats.get(f"ts_s{i + 1}_auc") for i in range(8)]
arch_df["rise_slope"] = [ts_feats.get(f"ts_s{i + 1}_slope") for i in range(8)]
arch_df["recovery_rate"] = [ts_feats.get(f"ts_s{i + 1}_recovery") for i in range(8)]
st.dataframe(arch_df, width="stretch")

card(
    "All 8 channels (`MOx-A/B/C`, `Electrochem-A/B`, `PID-Sim`, `NDIR-Sim`, `QCM-Sim`) use "
    "distinct invented mathematical response and drift curves. They are NOT calibrated against real "
    "chemical vapors or physical sensor hardware."
)
