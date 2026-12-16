"""Professional CANINEX Screening Report formatter and UI renderer."""
from typing import Any, Dict

import streamlit as st

from utils.disclaimers import REPORT_LIMITATIONS_NOTICE


def build_screening_report_dict(
    reference_id: str,
    scenario_name: str,
    environment: str,
    timestamp_utc: str,
    result: Dict[str, Any],
    env_summary: Dict[str, Any],
    analysis_type: str = "SYNTHETIC SIMULATION",
) -> Dict[str, Any]:
    """Build a structured, auditable CANINEX screening report payload."""
    return {
        "report_header": "CANINEX — SCREENING REPORT",
        "inspection_reference": reference_id,
        "scenario": scenario_name,
        "environment": environment,
        "date_time_utc": timestamp_utc,
        "analysis_type": analysis_type,
        "screening_status": result["screening_status"],
        "reference_class": result["reference_class_display"],
        "raw_reference_key": result.get("raw_top_class"),
        "model_confidence_pct": round(float(result["confidence"]) * 100.0, 1),
        "margin_pct": round(float(result["margin"]) * 100.0, 1),
        "normalized_entropy": round(float(result["normalized_entropy"]), 3),
        "ood_score": result.get("ood_score"),
        "ood_threshold": result.get("ood_threshold"),
        "measurement_quality": result["measurement_quality"],
        "model_used": f"{result['model_used']} (v{result.get('model_version', '2.0.0')})",
        "bundle_id": result.get("bundle_id", "N/A"),
        "uncertainty_reasons": result.get("uncertainty_reasons", []),
        "environmental_conditions": env_summary,
        "important_notice": REPORT_LIMITATIONS_NOTICE,
    }


def format_report_text(report: Dict[str, Any]) -> str:
    """Format a CANINEX screening report as clean plain-text / Markdown."""
    env = report.get("environmental_conditions", {})
    reasons = report.get("uncertainty_reasons", [])
    reasons_block = "\n".join(f"  - {r}" for r in reasons) if reasons else "  - None flagged"

    return (
        f"CANINEX – SCREENING REPORT\n"
        f"{'=' * 48}\n"
        f"Inspection Reference : {report['inspection_reference']}\n"
        f"Scenario             : {report['scenario']} ({report['environment']})\n"
        f"Date & Time          : {report['date_time_utc']}\n"
        f"Screening Status     : {report['screening_status']}\n"
        f"Reference Class      : {report['reference_class']}\n"
        f"Model Confidence     : {report['model_confidence_pct']:.1f}% (illustrative model output)\n"
        f"Decision Margin      : {report['margin_pct']:.1f}%\n"
        f"Measurement Quality  : {report['measurement_quality']}\n"
        f"Model Used           : {report['model_used']} [{report['bundle_id']}]\n"
        f"Analysis Type        : {report['analysis_type']}\n"
        f"Environment          : Temp {env.get('temperature', 'n/a')}°C | "
        f"Humidity {env.get('humidity', 'n/a')}% | "
        f"Noise {env.get('noise_intensity', 'n/a')} | "
        f"Drift {env.get('sensor_drift', 'n/a')}\n"
        f"Uncertainty Notes    :\n{reasons_block}\n\n"
        f"Important Notice:\n"
        f"{report['important_notice']}\n"
    )


def render_screening_report_card(report: Dict[str, Any]) -> None:
    """Render the formal CANINEX screening report card in Streamlit."""
    status = report["screening_status"]
    if status == "POSSIBLE TARGET SIGNATURE MATCH":
        badge_cls = "badge-match"
    elif status == "NO RECOGNISED TARGET SIGNATURE":
        badge_cls = "badge-clear"
    else:
        badge_cls = "badge-unknown"

    type_badge = (
        "badge-synthetic"
        if "SYNTHETIC" in report["analysis_type"].upper()
        else "badge-experimental"
    )
    env = report.get("environmental_conditions", {})
    reasons = report.get("uncertainty_reasons", [])
    reasons_html = (
        "".join(f"<li>{r}</li>" for r in reasons)
        if reasons
        else "<li>All signal quality and uncertainty checks passed.</li>"
    )

    st.markdown(
        f"""
        <div class="caninex-report-box">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; border-bottom:1px solid rgba(0,229,255,0.25); padding-bottom:10px; margin-bottom:14px;">
                <div>
                    <div style="font-size:1.15rem; font-weight:800; letter-spacing:0.10em; color:#00e5ff;">
                        CANINEX – SCREENING REPORT
                    </div>
                    <div style="font-size:0.82rem; color:#94a3b8;">
                        Inspection Reference: <strong>{report['inspection_reference']}</strong> &nbsp;|&nbsp; {report['date_time_utc']}
                    </div>
                </div>
                <div>
                    <span class="caninex-badge {type_badge}">{report['analysis_type']}</span>
                    <span class="caninex-badge {badge_cls}">{status}</span>
                </div>
            </div>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-bottom:14px;">
                <div><span style="color:#94a3b8; font-size:0.80rem;">SCENARIO & CONTEXT</span><br><strong>{report['scenario']}</strong><br><span style="font-size:0.85rem; color:#cbd5e1;">{report['environment']}</span></div>
                <div><span style="color:#94a3b8; font-size:0.80rem;">REFERENCE CLASS</span><br><strong>{report['reference_class']}</strong></div>
                <div><span style="color:#94a3b8; font-size:0.80rem;">MODEL OUTPUT (ILLUSTRATIVE)</span><br><strong>{report['model_confidence_pct']:.1f}%</strong> confidence · {report['margin_pct']:.1f}% margin</div>
                <div><span style="color:#94a3b8; font-size:0.80rem;">MEASUREMENT & MODEL</span><br>Quality: <strong>{report['measurement_quality']}</strong><br><span style="font-size:0.82rem; color:#cbd5e1;">{report['model_used']}</span></div>
            </div>
            <div style="background:rgba(255,255,255,0.03); border-radius:8px; padding:10px 14px; margin-bottom:12px; font-size:0.86rem;">
                <strong>Environmental Telemetry:</strong>
                Temp = {env.get('temperature', 'n/a')} °C &nbsp;|&nbsp;
                Humidity = {env.get('humidity', 'n/a')}% &nbsp;|&nbsp;
                Background Interference = {env.get('background_interference', 'n/a')} &nbsp;|&nbsp;
                Drift = {env.get('sensor_drift', 'n/a')} &nbsp;|&nbsp;
                Duration = {env.get('duration_s', 'n/a')} s
                <ul style="margin:6px 0 0 18px; color:#cbd5e1;">{reasons_html}</ul>
            </div>
            <div style="background:rgba(255,92,92,0.10); border-left:4px solid #ff5c5c; border-radius:6px; padding:10px 12px; font-size:0.84rem; color:#fecaca;">
                <strong>Important Notice:</strong> {report['important_notice']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
