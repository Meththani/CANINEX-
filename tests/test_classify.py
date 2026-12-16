import pytest

from generate_dataset import generate_caninex_dataset
from ml.classify import classify_sample
from ml.train import train_mode


@pytest.fixture(scope="module")
def trained_small_bundle(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("classify_bundle")
    df = generate_caninex_dataset(n_sessions=4, samples_per_class_per_session=4)
    csv_path = tmp_dir / "ds.csv"
    df.to_csv(csv_path, index=False)
    bundle = train_mode(csv_path, tmp_dir / "model.joblib", mode_name="caninex_test")
    return bundle, df


def test_classify_returns_valid_structure(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()
    result = classify_sample(bundle, row)

    assert "screening_status" in result
    assert "top_prediction" in result
    assert "class_probabilities" in result
    assert "is_unknown" in result
    assert "ood_score" in result
    assert "disclaimer" in result
    probs_sum = sum(result["class_probabilities"].values())
    assert abs(probs_sum - 1.0) < 1e-3


def test_classify_disclaimer_present_and_non_assertive(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()
    result = classify_sample(bundle, row)
    text = result["disclaimer"].lower()
    assert "not proof" in text
    assert "consum" in text


def test_classify_unknown_on_ambiguous_centroid(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()
    for col in df.columns:
        if col.startswith("sensor_") or col.startswith("ts_"):
            row[col] = float(df[col].mean())
    row["humidity"] = float(df["humidity"].mean())
    row["temperature"] = float(df["temperature"].mean())

    result = classify_sample(bundle, row)
    assert result["is_unknown"] is True
    assert result["top_prediction"] == "UNKNOWN / INCONCLUSIVE"
    assert result["screening_status"] in {"INCONCLUSIVE RESULT", "UNKNOWN PATTERN"}


def test_classify_ood_extreme_vector_flagged_unknown(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()
    for i in range(1, 9):
        row[f"sensor_{i}"] = 25.0
    result = classify_sample(bundle, row)
    assert result["is_ood"] is True
    assert result["is_unknown"] is True
    assert result["screening_status"] == "UNKNOWN PATTERN"


def test_classify_poor_quality_and_invalid_inputs(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()

    poor_res = classify_sample(bundle, row, measurement_quality="Poor")
    assert poor_res["screening_status"] == "POOR-QUALITY MEASUREMENT"
    assert poor_res["is_unknown"] is True

    bad_row = dict(row)
    bad_row["sensor_1"] = float("nan")
    bad_row["sensor_2"] = float("nan")
    inv_res = classify_sample(bundle, bad_row)
    assert inv_res["screening_status"] == "INVALID INPUT"
    assert inv_res["is_unknown"] is True


def test_classify_clean_air_returns_no_target_signature(trained_small_bundle):
    bundle, df = trained_small_bundle
    clean_rows = df[df["label"] == "clean_air"]
    row = clean_rows.iloc[0].to_dict()
    result = classify_sample(bundle, row)
    if not result["is_unknown"]:
        assert result["screening_status"] == "NO RECOGNISED TARGET SIGNATURE"


def test_classify_specific_model_selection(trained_small_bundle):
    bundle, df = trained_small_bundle
    row = df.iloc[0].to_dict()
    for name in bundle["models"]:
        result = classify_sample(bundle, row, model_name=name)
        assert result["model_used"] == name
