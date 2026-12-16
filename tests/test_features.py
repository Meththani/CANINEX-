import pandas as pd
import pytest

from generate_dataset import generate_caninex_dataset
from ml.features import (
    SENSOR_COLS,
    build_feature_frame,
    has_genuine_timeseries_columns,
    prepare_pipeline_inputs,
)


def test_build_feature_frame_no_nans():
    df = generate_caninex_dataset(n_sessions=2, samples_per_class_per_session=2)
    X = build_feature_frame(df)
    assert not X.isna().any().any()
    assert "cross_channel_mean" in X.columns


def test_build_feature_frame_includes_environment_dummies():
    df = generate_caninex_dataset(n_sessions=3, samples_per_class_per_session=2)
    X = build_feature_frame(df)
    env_cols = [c for c in X.columns if c.startswith("env_")]
    assert len(env_cols) >= 1


def test_missing_column_raises_valueerror():
    df = pd.DataFrame({"sensor_1": [1, 2]})
    with pytest.raises(ValueError):
        build_feature_frame(df)


def test_invalid_numeric_data_raises_valueerror():
    df = generate_caninex_dataset(n_sessions=1, samples_per_class_per_session=2)
    df["humidity"] = df["humidity"].astype(object)
    df.loc[df.index[0], "humidity"] = "not_a_number"
    with pytest.raises(ValueError):
        build_feature_frame(df)


def test_no_artificial_timeseries_features_when_absent():
    df = generate_caninex_dataset(
        n_sessions=2, samples_per_class_per_session=2, include_timeseries_features=False
    )
    assert has_genuine_timeseries_columns(df) is False
    X_df, num_cols, _, used_ts = prepare_pipeline_inputs(df, include_timeseries="auto")
    assert used_ts is False
    assert not any(c.startswith("ts_") for c in X_df.columns)
    assert set(SENSOR_COLS).issubset(set(num_cols))
