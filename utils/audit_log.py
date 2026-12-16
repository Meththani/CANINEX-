"""
Local non-PII inspection history and audit logging for CANINEX.

Records only sample reference IDs, scenario codes, environmental conditions,
measurement quality, and model screening metadata. Personal identity, biometric,
or subject-identifying fields are never collected or stored.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

AUDIT_LOG_PATH = Path(__file__).parent.parent / "data" / "inspection_audit_log.jsonl"


def next_reference_id(existing_count: int, analysis_type: str = "SYNTHETIC SIMULATION") -> str:
    prefix = "DEMO" if "SYNTHETIC" in analysis_type.upper() else "EXP"
    return f"CNX-{prefix}-2026-{existing_count + 1:03d}"


def load_audit_records(log_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    eff_path = log_path or AUDIT_LOG_PATH
    if not eff_path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with eff_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def append_audit_record(
    record: Dict[str, Any], log_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Append a non-PII screening record to the local JSONL audit log."""
    eff_path = log_path or AUDIT_LOG_PATH
    eff_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_audit_records(eff_path)
    clean_record = dict(record)
    clean_record.setdefault(
        "reference_id",
        next_reference_id(len(existing), clean_record.get("analysis_type", "SYNTHETIC SIMULATION")),
    )
    clean_record.setdefault(
        "timestamp_utc",
        datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
    with eff_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(clean_record) + "\n")
    return clean_record


def audit_records_dataframe(log_path: Optional[Path] = None) -> pd.DataFrame:
    records = load_audit_records(log_path)
    if not records:
        return pd.DataFrame(
            columns=[
                "reference_id",
                "timestamp_utc",
                "scenario_name",
                "environment",
                "analysis_type",
                "screening_status",
                "reference_class_display",
                "confidence_pct",
                "measurement_quality",
                "model_used",
            ]
        )
    return pd.DataFrame(records)


def clear_audit_records(log_path: Optional[Path] = None) -> None:
    eff_path = log_path or AUDIT_LOG_PATH
    if eff_path.exists():
        eff_path.unlink()
