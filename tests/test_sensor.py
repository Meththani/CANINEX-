import numpy as np
import pytest

from simulator.profiles import CLASSES, N_CHANNELS
from simulator.sensor_array import (
    EnvironmentParams,
    assess_measurement_quality,
    extract_features,
    extract_timeseries_features,
    simulate_repeat_measurements,
    simulate_sensor_timeseries,
)


def test_timeseries_shape_and_configurable_duration():
    env = EnvironmentParams(duration_s=15.0)
    rng = np.random.default_rng(0)
    t, readings = simulate_sensor_timeseries("clean_air", env, rng=rng)
    assert readings.shape[1] == N_CHANNELS
    assert len(t) == readings.shape[0]
    assert np.isclose(t[-1], 15.0)


def test_reproducibility_with_seed():
    env = EnvironmentParams()
    r1 = np.random.default_rng(123)
    r2 = np.random.default_rng(123)
    _, a = simulate_sensor_timeseries("tobacco_like", env, rng=r1)
    _, b = simulate_sensor_timeseries("tobacco_like", env, rng=r2)
    assert np.allclose(a, b)


def test_feature_extraction_length_and_nonnegative():
    env = EnvironmentParams()
    rng = np.random.default_rng(1)
    t, readings = simulate_sensor_timeseries("cannabis_like", env, rng=rng)
    feats = extract_features(readings)
    assert feats.shape == (N_CHANNELS,)
    assert (feats >= 0).all()

    ts_feats = extract_timeseries_features(t, readings)
    assert "ts_s1_auc" in ts_feats
    assert "ts_s1_slope" in ts_feats
    assert "ts_s1_recovery" in ts_feats
    assert "ts_cross_peak_mean" in ts_feats


def test_invalid_label_raises():
    env = EnvironmentParams()
    with pytest.raises(ValueError):
        simulate_sensor_timeseries("not_a_real_class", env)


def test_all_classes_simulate_without_nan():
    env = EnvironmentParams()
    for cls in CLASSES:
        rng = np.random.default_rng(5)
        _, readings = simulate_sensor_timeseries(cls, env, rng=rng)
        assert not np.isnan(readings).any()


def test_sample_strength_increases_peak_response():
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    weak = EnvironmentParams(sample_strength=0.2, noise_intensity=0.0)
    strong = EnvironmentParams(sample_strength=2.0, noise_intensity=0.0)
    _, r_weak = simulate_sensor_timeseries("heroin_like", weak, rng=rng1)
    _, r_strong = simulate_sensor_timeseries("heroin_like", strong, rng=rng2)
    assert extract_features(r_strong).sum() > extract_features(r_weak).sum()


def test_missing_and_malfunction_channels_affect_quality():
    env = EnvironmentParams(
        malfunction_channels=(0, 1),
        missing_channels=(2, 3),
        inconsistency_factor=0.6,
    )
    rng = np.random.default_rng(11)
    _, readings = simulate_sensor_timeseries("cocaine_like", env, rng=rng)
    assert np.isnan(readings[:, 2]).all()
    assert np.isnan(readings[:, 3]).all()
    quality = assess_measurement_quality(readings, env)
    assert quality["quality_label"] == "Invalid"
    assert len(quality["missing_channels"]) == 2
    assert len(quality["issues"]) >= 2


def test_repeat_measurements_returns_consistency_stats():
    env = EnvironmentParams(noise_intensity=0.05)
    rep = simulate_repeat_measurements("mdma_like", env, n_repeats=3, seed=42)
    assert rep["runs"].shape[0] == 3
    assert rep["feature_matrix"].shape == (3, N_CHANNELS)
    assert rep["repeatability_cv"] >= 0.0
