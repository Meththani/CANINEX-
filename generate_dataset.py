"""
Deterministic synthetic dataset generator for CANINEX.

Generates reproducible synthetic screening datasets across the 5 CANINEX
law-enforcement inspection scenarios:
  - airport_luggage
  - vehicle_inspection
  - parcel_inspection
  - storage_facility
  - indoor_inspection

Every row uses deterministic sample IDs (no random UUIDs), genuine time-series
features computed from simulated waveforms, explicit synthetic provenance
flags (is_synthetic=True), and deterministic experiment timestamps.
No real chemical, biological, or personal data is used or produced.
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from simulator.profiles import CLASSES
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_sensor_timeseries,
)
from utils.scenarios import SCENARIO_KEYS, SCENARIOS

SEED = 42
DATA_DIR = Path(__file__).parent / "data"
BASE_EPOCH = datetime(2026, 1, 15, 8, 0, 0, tzinfo=timezone.utc)


def generate_caninex_dataset(
    n_sessions: int = 15,
    samples_per_class_per_session: int = 8,
    seed: int = SEED,
    include_timeseries_features: bool = True,
) -> pd.DataFrame:
    """Generate the reproducible CANINEX multi-scenario synthetic dataset."""
    rng = np.random.default_rng(seed)
    rows = []
    experiment_id = f"EXP-CANINEX-SEED{seed}"
    sample_counter = 0

    for s in range(n_sessions):
        scenario_key = SCENARIO_KEYS[s % len(SCENARIO_KEYS)]
        scenario = SCENARIOS[scenario_key]
        session_id = f"caninex_sess_{s:03d}"
        session_drift = float(rng.uniform(0.0, 0.55))
        session_env = str(rng.choice(scenario.environments))

        for cls in CLASSES:
            for i in range(samples_per_class_per_session):
                humidity = float(rng.uniform(*scenario.humidity_range))
                temperature = float(rng.uniform(*scenario.temperature_range))
                interference = float(rng.uniform(*scenario.interference_range))
                noise = float(rng.uniform(*scenario.noise_range))
                duration_s = float(round(rng.uniform(9.0, 16.0), 1))
                sample_strength = float(rng.uniform(0.65, 1.40))

                env = EnvironmentParams(
                    humidity=humidity,
                    temperature=temperature,
                    background_interference=interference,
                    sensor_drift=session_drift,
                    noise_intensity=noise,
                    sample_strength=sample_strength,
                    duration_s=duration_s,
                )
                t, readings = simulate_sensor_timeseries(cls, env, rng=rng)
                peak_feats = extract_features(readings)
                quality = assess_measurement_quality(readings, env)

                ts_utc = (BASE_EPOCH + timedelta(seconds=sample_counter * 45)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                sample_id = f"CNX-SYN-S{s:03d}-{cls[:4].upper()}-{i:03d}"

                row = {
                    "sample_id": sample_id,
                    "scenario": scenario_key,
                    "session_id": session_id,
                    "environment": session_env,
                    "temperature": round(temperature, 2),
                    "humidity": round(humidity, 2),
                    "duration_s": duration_s,
                    "measurement_quality": quality["quality_label"],
                    "quality_score": quality["quality_score"],
                    "label": cls,
                    "data_source": "CANINEX Synthetic Simulator v2.0",
                    "is_synthetic": True,
                    "experiment_id": experiment_id,
                    "timestamp": ts_utc,
                }
                for ch in range(8):
                    row[f"sensor_{ch + 1}"] = round(float(peak_feats[ch]), 5)

                if include_timeseries_features:
                    ts_feats = extract_timeseries_features(t, readings)
                    row.update(ts_feats)

                rows.append(row)
                sample_counter += 1

    return pd.DataFrame(rows)


def generate_object_dataset(
    n_sessions: int = 6,
    samples_per_class_per_session: int = 12,
    seed: int = SEED,
) -> pd.DataFrame:
    """Backward-compatible helper returning deterministic synthetic scenario rows."""
    df = generate_caninex_dataset(
        n_sessions=n_sessions,
        samples_per_class_per_session=samples_per_class_per_session,
        seed=seed,
        include_timeseries_features=True,
    )
    df["mode"] = "caninex_screening"
    return df


def main(argv: Optional[list] = None):
    parser = argparse.ArgumentParser(description="Generate CANINEX synthetic screening dataset")
    parser.add_argument("--out-dir", default=str(DATA_DIR))
    parser.add_argument("--sessions", type=int, default=15)
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = generate_caninex_dataset(
        n_sessions=args.sessions,
        samples_per_class_per_session=args.samples_per_class,
        seed=args.seed,
    )
    out_path = out_dir / "caninex_synthetic_dataset.csv"
    df.to_csv(out_path, index=False)

    print(f"Wrote {len(df)} deterministic synthetic rows across {df['scenario'].nunique()} scenarios -> {out_path}")
    print(f"Sessions: {df['session_id'].nunique()} | Classes: {df['label'].nunique()} | Seed: {args.seed}")
    print("All records are explicitly labeled is_synthetic=True. No real chemical data used.")


if __name__ == "__main__":
    main()
