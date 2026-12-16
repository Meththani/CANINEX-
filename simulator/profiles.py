"""
Synthetic sensor-response profile definitions for CANINEX.

IMPORTANT: Every profile below is an INVENTED mathematical construct used to
generate reproducible synthetic data for a software simulation. None of these
numbers are derived from, or claimed to represent, real chemical signatures,
real gas-sensor calibration data, or real substance fingerprints. They exist
solely to provide reproducible, illustrative synthetic classes for AI/ML
pattern-recognition research.
"""

import numpy as np

from utils.constants import CLASS_DISPLAY_NAMES

SEED = 42

# Generic categories of gas-sensing technology referenced in e-nose literature
# (metal-oxide, electrochemical, photoionization, non-dispersive infrared,
# quartz crystal microbalance). These are conceptual channel descriptors only --
# no real hardware calibration data or chemistry is attached.
SENSOR_NAMES = [
    "MOx-A",
    "MOx-B",
    "MOx-C",
    "Electrochem-A",
    "Electrochem-B",
    "PID-Sim",
    "NDIR-Sim",
    "QCM-Sim",
]
N_CHANNELS = len(SENSOR_NAMES)

# Distinct mathematical curve archetypes assigned to each virtual channel so the
# 8 channels exhibit heterogeneous rise/saturation/recovery dynamics.
CHANNEL_ARCHETYPES = [
    {"name": "MOx-A", "curve": "mox_power", "rise_scale": 0.90, "decay_scale": 1.15, "drift_scale": 1.25},
    {"name": "MOx-B", "curve": "mox_power", "rise_scale": 1.05, "decay_scale": 1.25, "drift_scale": 1.30},
    {"name": "MOx-C", "curve": "mox_power", "rise_scale": 1.15, "decay_scale": 1.10, "drift_scale": 1.15},
    {"name": "Electrochem-A", "curve": "electrochem_exp", "rise_scale": 1.10, "decay_scale": 1.00, "drift_scale": 0.80},
    {"name": "Electrochem-B", "curve": "electrochem_exp", "rise_scale": 1.20, "decay_scale": 0.95, "drift_scale": 0.75},
    {"name": "PID-Sim", "curve": "pid_rapid", "rise_scale": 0.55, "decay_scale": 0.65, "drift_scale": 0.60},
    {"name": "NDIR-Sim", "curve": "ndir_steady", "rise_scale": 0.75, "decay_scale": 0.75, "drift_scale": 0.35},
    {"name": "QCM-Sim", "curve": "qcm_adsorption", "rise_scale": 1.45, "decay_scale": 1.55, "drift_scale": 0.95},
]

CLASSES = [
    "clean_air",
    "tobacco_like",
    "cannabis_like",
    "cocaine_like",
    "heroin_like",
    "methamphetamine_like",
    "mdma_like",
    "fentanyl_like",
    "other_unknown",
]


def get_class_display_name(label: str) -> str:
    """Return a non-assertive display description for a synthetic class."""
    return CLASS_DISPLAY_NAMES.get(label, f"Simulated Pattern ({label})")


def _generate_profiles(seed: int = SEED) -> dict:
    """Deterministically invent an 8-dimensional synthetic response profile
    for each illustrative class."""
    rng = np.random.default_rng(seed)
    profiles = {}
    for cls in CLASSES:
        if cls == "clean_air":
            vec = rng.uniform(0.02, 0.08, size=N_CHANNELS)
            strength = 0.1
        elif cls == "other_unknown":
            # Deliberately broad/unstructured profile representing an
            # uncatalogued synthetic pattern outside the primary reference classes.
            vec = rng.uniform(0.1, 1.0, size=N_CHANNELS)
            strength = float(rng.uniform(0.3, 1.0))
        else:
            vec = rng.uniform(0.35, 1.5, size=N_CHANNELS)
            strength = float(rng.uniform(0.7, 1.2))
        profiles[cls] = {
            "channel_multipliers": vec,
            "base_strength": float(strength),
            "humidity_sensitivity": rng.uniform(-0.3, 0.3, size=N_CHANNELS),
            "temperature_sensitivity": rng.uniform(-0.3, 0.3, size=N_CHANNELS),
        }
    return profiles


CLASS_PROFILES = _generate_profiles()
