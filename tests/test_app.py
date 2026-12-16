import glob
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _all_app_files():
    return ["app.py"] + sorted(glob.glob(str(ROOT / "pages" / "*.py")))


def test_app_file_exists_and_uses_caninex_branding():
    app_path = ROOT / "app.py"
    assert app_path.exists()
    content = app_path.read_text(encoding="utf-8")
    assert "CANINEX" in content
    for rel in _all_app_files():
        p = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        text = p.read_text(encoding="utf-8")
        assert "NoseGuard" not in text, f"Legacy branding found in {rel}"


def test_all_nine_pages_exist():
    pages = sorted(glob.glob(str(ROOT / "pages" / "*.py")))
    assert len(pages) == 8, "Expected 8 pages alongside Command Dashboard (9 total)"


@pytest.mark.parametrize(
    "rel_path",
    [
        "app.py",
        "pages/1_Police_Inspection_Simulator.py",
        "pages/2_Electronic_Nose_Simulator.py",
        "pages/3_Screening_Results.py",
        "pages/4_AI_Model_Analysis.py",
        "pages/5_Dataset_Explorer.py",
        "pages/6_Model_Performance.py",
        "pages/7_Inspection_History_and_Audit.py",
        "pages/8_Research_and_Validation.py",
    ],
)
def test_page_runs_without_exception(rel_path):
    from streamlit.testing.v1 import AppTest

    full_path = ROOT / rel_path
    assert full_path.exists(), f"missing page file: {rel_path}"
    at = AppTest.from_file(str(full_path))
    at.run(timeout=60)
    assert not at.exception, f"{rel_path} raised: {at.exception}"


def test_police_inspection_start_screening_produces_result(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import utils.audit_log as audit_log

    # Isolate audit log writes during automated UI test
    monkeypatch.setattr(audit_log, "AUDIT_LOG_PATH", tmp_path / "test_audit.jsonl")

    at = AppTest.from_file(str(ROOT / "pages" / "1_Police_Inspection_Simulator.py"))
    at.run(timeout=60)
    if at.error:
        pytest.skip("caninex_model.joblib not trained yet; run train_nose.py first")

    at.button[0].click().run(timeout=60)
    assert not at.exception
    assert len(at.main.get("metric")) >= 4
