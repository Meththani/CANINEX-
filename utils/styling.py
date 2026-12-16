"""CANINEX forensic-technology UI theme and reusable components."""
import streamlit as st

from .constants import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    APP_TAGLINE,
    APP_TITLE,
    CARD_BG,
    PRIMARY_BG,
    SECONDARY_BG,
    TEXT_LIGHT,
    TEXT_MUTED,
    WARNING_RED,
)


def apply_theme():
    """Apply CANINEX dark-navy and electric-cyan forensic dashboard theme."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at top right, #0e2252 0%, {PRIMARY_BG} 52%, #030816 100%);
            color: {TEXT_LIGHT};
        }}
        h1, h2, h3, h4 {{
            color: {ACCENT_CYAN} !important;
            font-family: 'Segoe UI', 'Inter', system-ui, sans-serif;
            letter-spacing: 0.02em;
        }}
        div[data-testid="stMetric"] {{
            background: linear-gradient(145deg, rgba(16,31,68,0.88), rgba(11,23,54,0.92));
            border: 1px solid rgba(41,121,255,0.45);
            border-top: 2px solid {ACCENT_CYAN};
            border-radius: 10px;
            padding: 12px 14px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
        }}
        .caninex-hero {{
            background: linear-gradient(125deg, rgba(16,31,68,0.95) 0%, rgba(11,23,54,0.95) 60%, rgba(0,229,255,0.10) 100%);
            border: 1px solid rgba(0,229,255,0.35);
            border-left: 5px solid {ACCENT_CYAN};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.35);
        }}
        .caninex-brand-title {{
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            color: {ACCENT_CYAN};
            margin: 0;
        }}
        .caninex-tagline {{
            font-size: 0.88rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            color: #93c5fd;
            margin-top: 4px;
        }}
        .caninex-card {{
            background: rgba(16, 31, 68, 0.72);
            border: 1px solid rgba(41, 121, 255, 0.28);
            border-left: 4px solid {ACCENT_CYAN};
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 12px;
        }}
        .caninex-warning {{
            background: rgba(255, 92, 92, 0.10);
            border: 1px solid rgba(255, 92, 92, 0.35);
            border-left: 4px solid {WARNING_RED};
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 14px;
            font-size: 0.92rem;
        }}
        .caninex-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-right: 6px;
        }}
        .badge-synthetic {{
            background: rgba(0, 229, 255, 0.14);
            color: {ACCENT_CYAN};
            border: 1px solid rgba(0, 229, 255, 0.45);
        }}
        .badge-experimental {{
            background: rgba(245, 158, 11, 0.16);
            color: {ACCENT_AMBER};
            border: 1px solid rgba(245, 158, 11, 0.45);
        }}
        .badge-match {{
            background: rgba(255, 92, 92, 0.16);
            color: #ff8a8a;
            border: 1px solid rgba(255, 92, 92, 0.50);
        }}
        .badge-clear {{
            background: rgba(16, 185, 129, 0.16);
            color: #6ee7b7;
            border: 1px solid rgba(16, 185, 129, 0.50);
        }}
        .badge-unknown {{
            background: rgba(245, 158, 11, 0.18);
            color: #fcd34d;
            border: 1px solid rgba(245, 158, 11, 0.55);
        }}
        .caninex-report-box {{
            background: linear-gradient(180deg, #0b1736 0%, #071026 100%);
            border: 1px solid rgba(0, 229, 255, 0.40);
            border-radius: 12px;
            padding: 20px 24px;
            font-family: 'Segoe UI', system-ui, sans-serif;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.40);
        }}
        .caninex-pulse {{
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: {ACCENT_CYAN};
            box-shadow: 0 0 8px {ACCENT_CYAN};
            margin-right: 8px;
            animation: caninexPulse 2.0s infinite ease-in-out;
        }}
        @keyframes caninexPulse {{
            0% {{ opacity: 0.45; transform: scale(0.92); }}
            50% {{ opacity: 1.0; transform: scale(1.15); }}
            100% {{ opacity: 0.45; transform: scale(0.92); }}
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {SECONDARY_BG} 0%, #060f26 100%);
            border-right: 1px solid rgba(41, 121, 255, 0.25);
        }}
        .caninex-sidebar-brand {{
            background: rgba(0, 229, 255, 0.06);
            border: 1px solid rgba(0, 229, 255, 0.28);
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 12px;
        }}
        .caninex-muted {{
            color: {TEXT_MUTED};
            font-size: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand():
    """Render consistent CANINEX identity block at top of sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="caninex-sidebar-brand">
            <div style="font-weight:800; letter-spacing:0.14em; color:{ACCENT_CYAN}; font-size:1.05rem;">
                <span class="caninex-pulse"></span>{APP_TITLE}
            </div>
            <div style="font-size:0.68rem; letter-spacing:0.08em; color:#93c5fd; margin-top:3px;">
                {APP_TAGLINE}
            </div>
            <div style="font-size:0.70rem; color:{TEXT_MUTED}; margin-top:4px;">
                Software-Only K9-Alternative Research Prototype
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(page_subtitle: str, badge_text: str = "SYNTHETIC SIMULATION"):
    """Render branded CANINEX page header."""
    st.markdown(
        f"""
        <div class="caninex-hero">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div class="caninex-brand-title">{APP_TITLE}</div>
                    <div class="caninex-tagline">{APP_TAGLINE}</div>
                </div>
                <div>
                    <span class="caninex-badge badge-synthetic">{badge_text}</span>
                </div>
            </div>
            <div style="margin-top:10px; color:{TEXT_LIGHT}; font-size:0.95rem;">
                {page_subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def card(markdown_text: str):
    st.markdown(f'<div class="caninex-card">{markdown_text}</div>', unsafe_allow_html=True)


def warning_banner(text: str):
    st.markdown(f'<div class="caninex-warning">{text}</div>', unsafe_allow_html=True)
