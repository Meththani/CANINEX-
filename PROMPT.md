# Project Specification — CANINEX

**Official Project Name:** CANINEX  
**Project Title:** AI-Powered Alternative to Traditional K9 Drug Detection Systems  
**Tagline:** Beyond Sniffer Dogs. Into Intelligent Detection.

## Objective

Provide a software-only AI/ML research prototype exploring how electronic-nose pattern recognition, environmental compensation, and conservative out-of-distribution (OOD) detection could support and eventually replace trained drug-detection canines in selected controlled law-enforcement screening operations.

## Non-Negotiable Scientific & Safety Requirements

- Software-only prototype: requires no physical e-nose hardware, Arduino, Raspberry Pi, gas sensors, or paid APIs.
- Clearly distinguishes three capability levels:
  1. Synthetic screening simulation.
  2. Analysis of externally supplied experimental sensor measurements (`UNVERIFIED_EXTERNAL`).
  3. Validated real-world chemical detection (not implemented).
- Synthetic sensor profiles and datasets are explicitly labeled (`is_synthetic=True`) with deterministic sample IDs.
- Never claims software simulation physically smells/detects real drugs or establishes consumption/impairment in a person.
- Never forces ambiguous or out-of-distribution inputs into a drug category; supports `POSSIBLE TARGET SIGNATURE MATCH`, `NO RECOGNISED TARGET SIGNATURE`, `UNKNOWN PATTERN`, `INCONCLUSIVE RESULT`, `POOR-QUALITY MEASUREMENT`, and `INVALID INPUT`.
- Zero personal identity data collected or stored in inspection audit logs.

## Implemented Components

- **5 Law-Enforcement Screening Scenarios:** Airport Inspection, Vehicle Inspection, Parcel Inspection, Storage Facility Inspection, Indoor Inspection (`utils/scenarios.py`).
- **8-Channel Virtual Electronic Nose:** Heterogeneous channel curve archetypes, baseline variation, drift, noise, temperature/humidity effects, background interference, configurable duration, fault/missing-channel simulation, inconsistency spikes, quality grading, repeat measurements, and genuine time-series feature extraction (`simulator/profiles.py`, `simulator/sensor_array.py`).
- **Leak-Free ML Pipeline & Evaluation:** Session-aware `GroupShuffleSplit` + `GroupKFold`, in-pipeline `ColumnTransformer`, validation-only model selection across Random Forest, SVM, Logistic Regression, and Gradient Boosting, untouched test evaluation with FPR/FNR/specificity/sensitivity/ROC/PR metrics, and validation-calibrated OOD + uncertainty gating (`ml/`).
- **Dataset Management:** Deterministic synthetic dataset generator (`generate_dataset.py`) and safe external CSV validation & compatibility checking (`utils/dataset_manager.py`).
- **9-Page CANINEX Forensic Dashboard:** Command Dashboard (`app.py`) + 8 specialized pages (`pages/1_*` through `pages/8_*`).

*(Note: Legacy CLI script names `generate_dataset.py`, `train_nose.py`, and `sensor.py` are preserved for entry-point compatibility while updated to CANINEX.)*
