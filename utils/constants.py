"""Shared constants and CANINEX branding configuration."""

APP_TITLE = "CANINEX"
APP_PROJECT_TITLE = "AI-Powered Alternative to Traditional K9 Drug Detection Systems"
APP_TAGLINE = "BEYOND SNIFFER DOGS. INTO INTELLIGENT DETECTION."
APP_SUBTITLE = f"{APP_PROJECT_TITLE} — {APP_TAGLINE}"
APP_VERSION = "2.0.0"

# Forensic-technology dark navy & electric-cyan palette
PRIMARY_BG = "#050d1f"
SECONDARY_BG = "#0b1736"
CARD_BG = "#101f44"
ACCENT_BLUE = "#2979ff"
ACCENT_CYAN = "#00e5ff"
ACCENT_EMERALD = "#10b981"
ACCENT_AMBER = "#f59e0b"
TEXT_LIGHT = "#e8f1ff"
TEXT_MUTED = "#94a3b8"
WARNING_RED = "#ff5c5c"

# Illustrative synthetic pattern classes (non-chemical, software-only)
CLASS_DISPLAY_NAMES = {
    "clean_air": "Simulated Clean Air / Baseline",
    "tobacco_like": "Simulated Tobacco-Like Pattern",
    "cannabis_like": "Simulated Cannabis-Like Pattern",
    "cocaine_like": "Simulated Cocaine-Like Pattern",
    "heroin_like": "Simulated Heroin-Like Pattern",
    "methamphetamine_like": "Simulated Methamphetamine-Like Pattern",
    "mdma_like": "Simulated MDMA-Like Pattern",
    "fentanyl_like": "Simulated Fentanyl-Like Pattern",
    "other_unknown": "Simulated Other / Uncatalogued Pattern",
}

TARGET_CLASSES = {
    "cannabis_like",
    "cocaine_like",
    "heroin_like",
    "methamphetamine_like",
    "mdma_like",
    "fentanyl_like",
}

BASELINE_CLASSES = {"clean_air", "tobacco_like"}

# Legacy environment lists kept for backward compatibility
OBJECT_ENVIRONMENTS = [
    "indoor_room",
    "outdoor_open",
    "vehicle_interior",
    "luggage_compartment",
    "storage_locker",
]
HUMAN_ENVIRONMENTS = [
    "controlled_lab_booth",
    "clinic_simulation_room",
    "field_simulation_tent",
]
