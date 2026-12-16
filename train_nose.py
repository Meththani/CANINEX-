"""CLI to train CANINEX synthetic screening models (legacy filename preserved)."""
from pathlib import Path

from ml.train import train_mode

DATA_DIR = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "models"


def _report(bundle):
    print(f"  Bundle ID  : {bundle['bundle_id']} (v{bundle['model_version']})")
    print(
        f"  Split      : train_val={bundle['n_train']} ({bundle['n_train_sessions']} sessions), "
        f"untouched_test={bundle['n_test']} ({bundle['n_test_sessions']} sessions)"
    )
    print(
        f"  Selected   : {bundle['best_model']} "
        f"(by {bundle['selection_criterion']})"
    )
    print("  Validation CV vs. Untouched Test Metrics (SYNTHETIC DATA ONLY):")
    for name, tm in bundle["metrics"].items():
        vm = bundle["validation_metrics"][name]
        auc = f"{tm['roc_auc_macro']:.3f}" if tm["roc_auc_macro"] is not None else "n/a"
        print(
            f"    {name:<22} "
            f"val_cv_f1={vm['cv_f1_macro_mean']:.3f}+/-{vm['cv_f1_macro_std']:.3f}  "
            f"test_acc={tm['accuracy']:.3f}  test_bal_acc={tm['balanced_accuracy']:.3f}  "
            f"test_f1={tm['f1_macro']:.3f}  roc_auc={auc}  "
            f"fpr={tm['fpr_macro']:.3f}"
        )


def main():
    csv_path = DATA_DIR / "caninex_synthetic_dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run `python generate_dataset.py` first."
        )

    print("Training CANINEX multi-scenario synthetic screening models...")
    bundle = train_mode(
        csv_path,
        MODEL_DIR / "caninex_model.joblib",
        mode_name="caninex",
        include_timeseries="auto",
        data_source="CANINEX Synthetic Simulator v2.0",
        label_verification_status="SYNTHETIC_ILLUSTRATIVE",
        is_synthetic=True,
    )
    _report(bundle)
    print(
        "\nNOTE: All metrics above describe performance on synthetic software-simulated "
        "patterns only and are NOT real-world chemical detection accuracy."
    )


if __name__ == "__main__":
    main()
