import pandas as pd

from generate_dataset import generate_caninex_dataset, generate_object_dataset
from simulator.profiles import CLASSES
from utils.dataset_manager import (
    load_uploaded_csv,
    validate_external_dataset,
)
from utils.scenarios import SCENARIO_KEYS


def test_caninex_dataset_schema_and_scenarios():
    df = generate_caninex_dataset(n_sessions=5, samples_per_class_per_session=2, seed=42)
    expected_cols = {
        "sample_id",
        "scenario",
        "session_id",
        "environment",
        "temperature",
        "humidity",
        "duration_s",
        "measurement_quality",
        "label",
        "data_source",
        "is_synthetic",
        "experiment_id",
        "timestamp",
    }
    expected_cols |= {f"sensor_{i}" for i in range(1, 9)}
    assert expected_cols.issubset(set(df.columns))
    assert df["is_synthetic"].all()
    assert set(df["label"].unique()) == set(CLASSES)
    assert set(df["scenario"].unique()) == set(SCENARIO_KEYS)


def test_dataset_is_bit_for_bit_reproducible_and_deterministic_ids():
    df1 = generate_caninex_dataset(n_sessions=5, samples_per_class_per_session=2, seed=42)
    df2 = generate_caninex_dataset(n_sessions=5, samples_per_class_per_session=2, seed=42)
    pd.testing.assert_frame_equal(df1, df2)
    assert df1["sample_id"].is_unique
    assert df1["sample_id"].str.startswith("CNX-SYN-").all()


def test_legacy_object_helper_still_works():
    df = generate_object_dataset(n_sessions=2, samples_per_class_per_session=2)
    assert df["is_synthetic"].all()
    assert df["sample_id"].is_unique


def test_session_grouping_consistent():
    df = generate_caninex_dataset(n_sessions=5, samples_per_class_per_session=2)
    assert df["session_id"].nunique() == 5
    rows_per_session = df.groupby("session_id").size()
    assert (rows_per_session == len(CLASSES) * 2).all()


def test_external_csv_upload_validation_and_provenance():
    df = generate_caninex_dataset(n_sessions=2, samples_per_class_per_session=2)
    # Strip synthetic flags and introduce one missing value to simulate external CSV
    ext = df[["sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6", "sensor_7", "sensor_8", "label"]].copy()
    ext.loc[0, "sensor_3"] = None
    csv_bytes = ext.to_csv(index=False).encode("utf-8")

    parsed, parse_errs = load_uploaded_csv(csv_bytes, "lab_sample.csv")
    assert not parse_errs
    assert parsed is not None

    report = validate_external_dataset(parsed, provenance={"source_name": "Test Lab"})
    assert report["is_valid"] is True
    assert report["total_missing_cells"] == 1
    assert report["has_timeseries_features"] is False
    assert report["provenance"]["label_verification_status"] == "UNVERIFIED_EXTERNAL"


def test_external_csv_rejects_bad_extension_and_non_numeric():
    _, errs = load_uploaded_csv(b"a,b\n1,2\n", "bad.exe")
    assert errs

    bad_df = pd.DataFrame(
        {
            **{f"sensor_{i}": [0.1, 0.2] for i in range(1, 9)},
            "label": ["a", "b"],
        }
    )
    bad_df["sensor_1"] = ["not_num", "0.2"]
    report = validate_external_dataset(bad_df)
    assert report["is_valid"] is False
    assert report["quality_grade"] == "Invalid"
