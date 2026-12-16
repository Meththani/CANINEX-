"""CANINEX — Page 8: Inspection History and Audit."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st

from utils.audit_log import audit_records_dataframe, clear_audit_records
from utils.constants import APP_TITLE
from utils.disclaimers import GLOBAL_DISCLAIMER
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Inspection History & Audit",
    page_icon="🧾",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Inspection History & Audit Log</strong> — Local, non-PII screening audit trail indexed "
    "by sample reference IDs, clearly separating synthetic simulations from external experimental checks.",
    badge_text="NON-PII AUDIT TRAIL",
)
warning_banner(GLOBAL_DISCLAIMER)

card(
    "**Privacy & Governance Commitment:** CANINEX stores only sample reference IDs (`CNX-DEMO-...` / "
    "`CNX-EXP-...`), scenario codes, environmental telemetry, and model uncertainty outputs. "
    "No personal names, biometric identifiers, vehicle plates, or individual identities are ever collected."
)

df = audit_records_dataframe()
if df.empty:
    st.info(
        "No inspection records logged yet. Go to **Police Inspection Simulator** and click "
        "**START SCREENING** to log a synthetic screening pass."
    )
else:
    f1, f2, f3 = st.columns(3)
    with f1:
        type_opts = ["All"] + sorted(df["analysis_type"].dropna().unique().tolist())
        sel_type = st.selectbox("Analysis Type", type_opts)
    with f2:
        scen_opts = ["All"] + sorted(df["scenario_name"].dropna().unique().tolist())
        sel_scen = st.selectbox("Scenario", scen_opts)
    with f3:
        stat_opts = ["All"] + sorted(df["screening_status"].dropna().unique().tolist())
        sel_stat = st.selectbox("Screening Status", stat_opts)

    view = df.copy()
    if sel_type != "All":
        view = view[view["analysis_type"] == sel_type]
    if sel_scen != "All":
        view = view[view["scenario_name"] == sel_scen]
    if sel_stat != "All":
        view = view[view["screening_status"] == sel_stat]

    st.metric("Matching Audit Records", len(view))
    st.dataframe(view.iloc[::-1], width="stretch")

    c1, c2 = st.columns([3, 1])
    with c1:
        st.download_button(
            "Export Audit Log (CSV)",
            data=view.to_csv(index=False),
            file_name="caninex_audit_log.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("Clear Local Audit History", type="secondary"):
            clear_audit_records()
            st.rerun()
