"""
Standalone CLI demo of the CANINEX virtual 8-channel electronic nose.

Run directly: `python sensor.py` to print a simulated reading and time-series
summary for every illustrative synthetic class. Entirely synthetic -- no real
hardware or chemistry.
"""
import numpy as np

from simulator.profiles import CLASSES, SENSOR_NAMES, get_class_display_name
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_sensor_timeseries,
)


def demo(label: str = "clean_air", seed: int = 42):
    rng = np.random.default_rng(seed)
    env = EnvironmentParams()
    t, readings = simulate_sensor_timeseries(label, env, rng=rng)
    feats = extract_features(readings)
    ts_feats = extract_timeseries_features(t, readings)
    quality = assess_measurement_quality(readings, env)

    print(
        f"[CANINEX SYNTHETIC DEMO] class='{label}' "
        f"({get_class_display_name(label)}) | Quality={quality['quality_label']} "
        f"({quality['quality_score']:.2f})"
    )
    for name, val in zip(SENSOR_NAMES, feats):
        print(f"  {name:>14}: peak={val:.4f}")
    print(
        f"  Cross-channel peak mean={ts_feats['ts_cross_peak_mean']:.4f}, "
        f"std={ts_feats['ts_cross_peak_std']:.4f}"
    )
    return t, readings, feats


if __name__ == "__main__":
    print("CANINEX — Beyond Sniffer Dogs. Into Intelligent Detection.")
    print("Software-only synthetic 8-channel e-nose CLI demonstration\n")
    for c in CLASSES:
        demo(c)
        print()
