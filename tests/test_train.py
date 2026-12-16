from generate_dataset import generate_caninex_dataset
from ml.train import train_mode


def test_train_mode_end_to_end_and_forensic_metrics(tmp_path):
    df = generate_caninex_dataset(n_sessions=5, samples_per_class_per_session=4)
    csv_path = tmp_path / "mini_dataset.csv"
    df.to_csv(csv_path, index=False)
    out_path = tmp_path / "mini_model.joblib"

    bundle = train_mode(csv_path, out_path, mode_name="caninex_test")

    assert out_path.exists()
    assert set(bundle["models"].keys()) == {
        "random_forest",
        "svm",
        "logistic_regression",
        "gradient_boosting",
    }
    assert bundle["best_model"] in bundle["models"]
    assert bundle["selection_criterion"] == "validation_cv_f1_macro_mean"
    assert bundle["is_synthetic"] is True
    assert bundle["model_version"] == "2.0.0"
    assert bundle["bundle_id"].startswith("CNX-MDL-")
    assert bundle["has_timeseries_features"] is True

    # Best model must match highest validation CV F1
    val = bundle["validation_metrics"]
    expected_best = max(val, key=lambda n: val[n]["cv_f1_macro_mean"])
    assert bundle["best_model"] == expected_best

    for m in bundle["metrics"].values():
        assert 0 <= m["accuracy"] <= 1
        assert 0 <= m["balanced_accuracy"] <= 1
        assert 0 <= m["f1_macro"] <= 1
        assert 0 <= m["specificity_macro"] <= 1
        assert 0 <= m["fpr_macro"] <= 1
        assert 0 <= m["fnr_macro"] <= 1
        assert "confusion_matrix" in m
        assert "per_class" in m
        assert "false_positive_analysis" in m


def test_train_mode_is_reproducible(tmp_path):
    df = generate_caninex_dataset(n_sessions=4, samples_per_class_per_session=4)
    csv_path = tmp_path / "ds.csv"
    df.to_csv(csv_path, index=False)

    b1 = train_mode(csv_path, tmp_path / "m1.joblib", mode_name="caninex_test", seed=42)
    b2 = train_mode(csv_path, tmp_path / "m2.joblib", mode_name="caninex_test", seed=42)

    assert b1["bundle_id"] == b2["bundle_id"]
    assert b1["metrics"]["random_forest"]["accuracy"] == b2["metrics"]["random_forest"]["accuracy"]
    assert b1["metrics"]["logistic_regression"]["f1_macro"] == b2["metrics"]["logistic_regression"]["f1_macro"]
