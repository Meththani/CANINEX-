"""
Virtual 8-channel electronic-nose sensor array simulator for CANINEX.

Entirely synthetic. No physical hardware, no real gas-sensor data, and no
real chemical response curves are used anywhere in this module. All channels,
response curves, drift, noise, malfunctions, and environmental interactions
are invented mathematical functions designed to explore pattern-recognition
pipelines and uncertainty handling in software.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .profiles import CHANNEL_ARCHETYPES, CLASS_PROFILES, N_CHANNELS, SENSOR_NAMES


@dataclass
class EnvironmentParams:
    """Adjustable synthetic environmental and acquisition conditions."""

    humidity: float = 45.0                 # percent, 0-100
    temperature: float = 22.0              # Celsius
    background_interference: float = 0.1   # 0-1, shared interference offset
    sensor_drift: float = 0.0              # 0-1, session/temporal drift magnitude
    noise_intensity: float = 0.08          # 0-1, random Gaussian noise scale
    sample_strength: float = 1.0           # 0-2, relative synthetic exposure strength
    duration_s: float = 12.0               # measurement duration in seconds
    malfunction_channels: Tuple[int, ...] = ()   # channel indices simulating sensor fault
    missing_channels: Tuple[int, ...] = ()       # channel indices producing NaN dropouts
    inconsistency_factor: float = 0.0      # 0-1, transient signal instability


def _compute_channel_curve(
    t: np.ndarray,
    exposure_end: float,
    peak_val: float,
    tau_rise: float,
    tau_decay: float,
    archetype: str,
) -> np.ndarray:
    """Generate distinct synthetic rise/recovery shapes per channel archetype."""
    signal = np.zeros_like(t, dtype=float)
    exposure_mask = t <= exposure_end
    decay_mask = ~exposure_mask

    if archetype == "mox_power":
        # Nonlinear power-law saturation + slower power-modulated recovery
        raw_rise = 1.0 - np.exp(-t[exposure_mask] / tau_rise)
        signal[exposure_mask] = peak_val * np.power(np.clip(raw_rise, 0.0, 1.0), 0.82)
        if decay_mask.any():
            val_at_cut = peak_val * np.power(
                max(1.0 - np.exp(-exposure_end / tau_rise), 0.0), 0.82
            )
            dt = t[decay_mask] - exposure_end
            signal[decay_mask] = val_at_cut / (1.0 + dt / (tau_decay * 0.85))
    elif archetype == "pid_rapid":
        # Rapid rise and fast flush-out decay
        signal[exposure_mask] = peak_val * (1.0 - np.exp(-t[exposure_mask] / (tau_rise * 0.55)))
        if decay_mask.any():
            val_at_cut = peak_val * (1.0 - np.exp(-exposure_end / (tau_rise * 0.55)))
            dt = t[decay_mask] - exposure_end
            signal[decay_mask] = val_at_cut * np.exp(-dt / (tau_decay * 0.6))
    elif archetype == "ndir_steady":
        # Sigmoidal-like plateau during exposure and clean linear-exponential flush
        s_t = t[exposure_mask]
        signal[exposure_mask] = peak_val * (1.0 - np.exp(-s_t / (tau_rise * 0.75)))
        if decay_mask.any():
            val_at_cut = peak_val * (1.0 - np.exp(-exposure_end / (tau_rise * 0.75)))
            dt = t[decay_mask] - exposure_end
            signal[decay_mask] = val_at_cut * np.exp(-dt / (tau_decay * 0.75))
    elif archetype == "qcm_adsorption":
        # Slower adsorption rise and lingering desorption tail
        signal[exposure_mask] = peak_val * (1.0 - np.exp(-t[exposure_mask] / (tau_rise * 1.45)))
        if decay_mask.any():
            val_at_cut = peak_val * (1.0 - np.exp(-exposure_end / (tau_rise * 1.45)))
            dt = t[decay_mask] - exposure_end
            signal[decay_mask] = val_at_cut * (0.2 + 0.8 * np.exp(-dt / (tau_decay * 1.45)))
    else:
        # Standard first-order exponential rise and decay (electrochemical)
        signal[exposure_mask] = peak_val * (1.0 - np.exp(-t[exposure_mask] / tau_rise))
        if decay_mask.any():
            val_at_cut = peak_val * (1.0 - np.exp(-exposure_end / tau_rise))
            dt = t[decay_mask] - exposure_end
            signal[decay_mask] = val_at_cut * np.exp(-dt / tau_decay)
    return signal


def simulate_sensor_timeseries(
    label: str,
    env: EnvironmentParams,
    duration_s: Optional[float] = None,
    n_points: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate an 8-channel synthetic time series for one screening sample.

    Models (all invented, synthetic):
      - channel-specific response curve archetypes
      - baseline offset & session/temporal drift
      - environmental interference (humidity, temperature, ambient background)
      - additive and signal-proportional measurement noise
      - configurable duration and sample-to-sample variability
      - optional simulated malfunction, missing readings (NaN), and inconsistency

    Returns (t, readings) with shapes (n_points,) and (n_points, N_CHANNELS).
    """
    if rng is None:
        rng = np.random.default_rng()
    if label not in CLASS_PROFILES:
        raise ValueError(f"Unknown synthetic class '{label}'")

    eff_duration = float(duration_s if duration_s is not None else env.duration_s)
    eff_duration = max(eff_duration, 2.0)
    eff_points = int(n_points if n_points is not None else max(40, round(eff_duration * 10)))

    profile = CLASS_PROFILES[label]
    t = np.linspace(0.0, eff_duration, eff_points)
    exposure_end = eff_duration * rng.uniform(0.45, 0.62)

    base_rise = rng.uniform(0.8, 2.0, size=N_CHANNELS)
    base_decay = rng.uniform(1.5, 4.0, size=N_CHANNELS)
    baseline = rng.normal(0.0, 0.02, size=N_CHANNELS)

    humidity_factor = 1.0 + profile["humidity_sensitivity"] * ((env.humidity - 45.0) / 45.0)
    temperature_factor = 1.0 + profile["temperature_sensitivity"] * ((env.temperature - 22.0) / 22.0)
    drift_offset = rng.normal(0.0, 1.0, size=N_CHANNELS) * env.sensor_drift * 0.05

    peak = (
        profile["channel_multipliers"]
        * profile["base_strength"]
        * env.sample_strength
        * humidity_factor
        * temperature_factor
    )
    peak = np.clip(peak, 0.0, None)

    readings = np.zeros((eff_points, N_CHANNELS), dtype=float)
    malfunction_set = set(env.malfunction_channels or ())
    missing_set = set(env.missing_channels or ())

    # Shared ambient interference wave across channels
    ambient_wave = env.background_interference * (
        rng.normal(0.05, 0.02) + 0.03 * np.sin(2.0 * np.pi * t / max(eff_duration, 1.0))
    )

    for c in range(N_CHANNELS):
        arch = CHANNEL_ARCHETYPES[c]
        if c in missing_set:
            readings[:, c] = np.nan
            continue

        if c in malfunction_set:
            # Simulated faulty channel: flatline dead or erratic rail saturation
            if c % 2 == 0:
                readings[:, c] = baseline[c] + rng.normal(0.0, 0.002, size=eff_points)
            else:
                readings[:, c] = np.clip(
                    2.5 + rng.normal(0.0, 0.35, size=eff_points), 0.0, 4.0
                )
            continue

        curve = _compute_channel_curve(
            t=t,
            exposure_end=exposure_end,
            peak_val=float(peak[c]),
            tau_rise=float(base_rise[c] * arch["rise_scale"]),
            tau_decay=float(base_decay[c] * arch["decay_scale"]),
            archetype=arch["curve"],
        )

        temporal_drift = (
            drift_offset[c] * arch["drift_scale"] * (0.5 + 0.5 * (t / eff_duration))
        )
        channel_signal = baseline[c] + temporal_drift + curve + ambient_wave

        additive_noise = rng.normal(
            0.0, max(env.noise_intensity, 1e-6) * 0.35, size=eff_points
        )
        multiplicative_noise = rng.normal(0.0, 0.28, size=eff_points) * max(peak[c], 0.05)

        if env.inconsistency_factor > 0.0:
            # Random transient spikes / dropouts simulating inconsistent acquisition
            spike_mask = rng.random(eff_points) < (0.10 * env.inconsistency_factor)
            spikes = spike_mask * rng.normal(0.0, 0.45 * env.inconsistency_factor, size=eff_points)
        else:
            spikes = 0.0

        readings[:, c] = channel_signal + additive_noise + multiplicative_noise + spikes

    return t, readings


def extract_features(readings: np.ndarray) -> np.ndarray:
    """Reduce an (n_points, N_CHANNELS) synthetic timeseries to 8 scalar
    peak-amplitude features (backward-compatible tabular summary).

    Missing (NaN) channels propagate NaN so downstream validation can flag
    missing sensor readings rather than silently imputing fabricated data.
    """
    baseline = readings[0, :]
    peak_amplitude = np.max(readings, axis=0) - baseline
    # Preserve NaNs where channels are missing; clip valid values >= 0
    valid = ~np.isnan(peak_amplitude)
    out = peak_amplitude.copy()
    out[valid] = np.clip(out[valid], 0.0, None)
    return out


def extract_timeseries_features(t: np.ndarray, readings: np.ndarray) -> Dict[str, float]:
    """Extract genuine time-series features from a full (t, readings) array.

    Computes per-channel and cross-channel metrics directly from observed
    time-series arrays without fabricating missing data:
      - max response (peak above start baseline)
      - min response
      - mean response
      - standard deviation
      - rise slope (initial exposure slope)
      - recovery rate (decay slope from peak to end)
      - total signal variation (mean absolute step change)
      - area under the curve (trapezoidal integration)
      - cross-channel summary relationships
    """
    if readings.ndim != 2 or readings.shape[1] != N_CHANNELS:
        raise ValueError(f"Expected readings shape (n_points, {N_CHANNELS}), got {readings.shape}")
    if len(t) != readings.shape[0] or len(t) < 4:
        raise ValueError("Time vector t must match readings rows and have >= 4 points")

    features: Dict[str, float] = {}
    n_pts = len(t)
    mid_idx = max(2, n_pts // 2)

    channel_means: List[float] = []
    channel_peaks: List[float] = []

    for c in range(N_CHANNELS):
        col = readings[:, c]
        idx = c + 1
        if np.isnan(col).any():
            for suffix in ("max", "min", "mean", "std", "slope", "recovery", "variation", "auc"):
                features[f"ts_s{idx}_{suffix}"] = float("nan")
            continue

        baseline = float(col[0])
        shifted = col - baseline
        peak_val = float(np.clip(np.max(shifted), 0.0, None))
        min_val = float(np.min(shifted))
        mean_val = float(np.mean(shifted))
        std_val = float(np.std(shifted))

        peak_pos = int(np.argmax(shifted))
        rise_end = max(1, min(peak_pos, mid_idx))
        dt_rise = float(max(t[rise_end] - t[0], 1e-6))
        rise_slope = float((shifted[rise_end] - shifted[0]) / dt_rise)

        dt_rec = float(max(t[-1] - t[peak_pos], 1e-6))
        recovery_rate = float((shifted[peak_pos] - shifted[-1]) / dt_rec) if peak_pos < n_pts - 1 else 0.0

        variation = float(np.mean(np.abs(np.diff(shifted))))
        auc = float(np.trapezoid(np.clip(shifted, 0.0, None), t)) if hasattr(np, "trapezoid") else float(np.trapz(np.clip(shifted, 0.0, None), t))

        features[f"ts_s{idx}_max"] = round(peak_val, 5)
        features[f"ts_s{idx}_min"] = round(min_val, 5)
        features[f"ts_s{idx}_mean"] = round(mean_val, 5)
        features[f"ts_s{idx}_std"] = round(std_val, 5)
        features[f"ts_s{idx}_slope"] = round(rise_slope, 5)
        features[f"ts_s{idx}_recovery"] = round(recovery_rate, 5)
        features[f"ts_s{idx}_variation"] = round(variation, 5)
        features[f"ts_s{idx}_auc"] = round(auc, 5)

        channel_means.append(mean_val)
        channel_peaks.append(peak_val)

    if channel_peaks:
        features["ts_cross_peak_mean"] = round(float(np.mean(channel_peaks)), 5)
        features["ts_cross_peak_std"] = round(float(np.std(channel_peaks)), 5)
        features["ts_cross_mean_avg"] = round(float(np.mean(channel_means)), 5)
    else:
        features["ts_cross_peak_mean"] = float("nan")
        features["ts_cross_peak_std"] = float("nan")
        features["ts_cross_mean_avg"] = float("nan")

    return features


def assess_measurement_quality(
    readings: np.ndarray,
    env: Optional[EnvironmentParams] = None,
) -> Dict[str, Any]:
    """Evaluate simulated signal integrity and produce a transparent quality grade."""
    issues: List[str] = []
    missing_channels: List[str] = []
    malfunctioning: List[str] = []

    for c in range(readings.shape[1]):
        col = readings[:, c]
        if np.isnan(col).any() or np.isinf(col).any():
            missing_channels.append(SENSOR_NAMES[c])
            continue
        col_std = float(np.std(col))
        col_max = float(np.max(col))
        if col_std < 0.005:
            malfunctioning.append(f"{SENSOR_NAMES[c]} (flatline)")
        elif col_max > 2.8:
            malfunctioning.append(f"{SENSOR_NAMES[c]} (rail saturation)")

    score = 1.0
    if missing_channels:
        issues.append(f"Missing/NaN readings on {len(missing_channels)} channel(s): {', '.join(missing_channels)}")
        score -= 0.35 * len(missing_channels)
    if malfunctioning:
        issues.append(f"Suspected channel fault on {', '.join(malfunctioning)}")
        score -= 0.25 * len(malfunctioning)

    if env is not None:
        if env.noise_intensity > 0.60:
            issues.append(f"Elevated measurement noise ({env.noise_intensity:.2f})")
            score -= 0.25
        elif env.noise_intensity > 0.45:
            issues.append(f"Moderate measurement noise ({env.noise_intensity:.2f})")
            score -= 0.10
        if env.sensor_drift > 0.65:
            issues.append(f"High sensor drift ({env.sensor_drift:.2f})")
            score -= 0.20
        if env.inconsistency_factor > 0.40:
            issues.append(f"Signal inconsistency / transient spikes ({env.inconsistency_factor:.2f})")
            score -= 0.25
        if env.humidity > 92.0 or env.humidity < 8.0:
            issues.append(f"Extreme humidity condition ({env.humidity:.1f}%)")
            score -= 0.10
        if env.duration_s < 5.0:
            issues.append(f"Short acquisition window ({env.duration_s:.1f}s)")
            score -= 0.10

    score = float(np.clip(score, 0.0, 1.0))

    if len(missing_channels) >= 2 or len(missing_channels) + len(malfunctioning) >= 4 or score < 0.25:
        label = "Invalid"
    elif score < 0.55 or len(missing_channels) == 1 or len(malfunctioning) >= 2:
        label = "Poor"
    elif score < 0.80 or len(malfunctioning) == 1:
        label = "Acceptable"
    else:
        label = "Good"

    return {
        "quality_label": label,
        "quality_score": round(score, 3),
        "missing_channels": missing_channels,
        "malfunctioning_channels": malfunctioning,
        "issues": issues,
    }


def simulate_repeat_measurements(
    label: str,
    env: EnvironmentParams,
    n_repeats: int = 3,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run multiple repeat measurements under the same nominal environment to assess consistency."""
    n_repeats = max(2, min(int(n_repeats), 10))
    base_rng = np.random.default_rng(seed)
    all_t = None
    runs: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []
    qualities: List[Dict[str, Any]] = []

    for _ in range(n_repeats):
        t, readings = simulate_sensor_timeseries(label, env, rng=base_rng)
        all_t = t
        runs.append(readings)
        feats_list.append(extract_features(readings))
        qualities.append(assess_measurement_quality(readings, env))

    stacked_runs = np.stack(runs, axis=0)          # (n_repeats, n_points, N_CHANNELS)
    stacked_feats = np.stack(feats_list, axis=0)   # (n_repeats, N_CHANNELS)
    mean_curve = np.nanmean(stacked_runs, axis=0)
    std_curve = np.nanstd(stacked_runs, axis=0)
    feat_mean = np.nanmean(stacked_feats, axis=0)
    feat_std = np.nanstd(stacked_feats, axis=0)

    valid_means = np.where(feat_mean > 1e-4, feat_mean, np.nan)
    cv_per_channel = np.nan_to_num(feat_std / valid_means, nan=0.0)
    mean_cv = float(np.mean(cv_per_channel))

    return {
        "t": all_t,
        "runs": stacked_runs,
        "mean_curve": mean_curve,
        "std_curve": std_curve,
        "feature_matrix": stacked_feats,
        "feature_mean": feat_mean,
        "feature_std": feat_std,
        "repeatability_cv": round(mean_cv, 4),
        "is_consistent": mean_cv < 0.35,
        "qualities": qualities,
    }


def generate_sample_features(
    label: str,
    env: EnvironmentParams,
    rng: Optional[np.random.Generator] = None,
    **kwargs,
) -> np.ndarray:
    """Convenience helper: simulate a full timeseries and reduce to 8 peak features."""
    _, readings = simulate_sensor_timeseries(label, env, rng=rng, **kwargs)
    return extract_features(readings)
