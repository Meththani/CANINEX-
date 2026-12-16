"""Standardized scientific, legal, and capability disclaimers for CANINEX."""

CAPABILITY_LEVELS = (
    "1. **Synthetic Screening Simulation** — Software-generated sensor waveforms "
    "and invented pattern classes used for algorithm and UX prototyping.\n"
    "2. **Analysis of Externally Supplied Experimental Measurements** — CSV import "
    "and validation for user-supplied laboratory/sensor data (unverified unless "
    "independently certified).\n"
    "3. **Validated Real-World Chemical Detection** — Requires physical gas-sensing "
    "hardware, certified reference standards, independent laboratory evaluation, and "
    "legal authorization (**NOT implemented in this software-only prototype**)."
)

GLOBAL_DISCLAIMER = (
    "⚠️ **SOFTWARE SIMULATION PROTOTYPE** — CANINEX is an AI research platform "
    "exploring future technology-based alternatives to traditional K9 drug-detection "
    "screening. Its built-in electronic-nose data is **100% synthetic**. It cannot "
    "physically smell, detect, or confirm real controlled substances, and no output "
    "may be used as forensic evidence or as the basis for police action against any person."
)

REPORT_LIMITATIONS_NOTICE = (
    "This is a synthetic software demonstration. It does not establish the presence "
    "of a real controlled substance, does not establish consumption or impairment in "
    "any person, and must not be used as forensic evidence or as the basis for arrest, "
    "search, or legal action."
)

EXTERNAL_DATA_DISCLAIMER = (
    "⚠️ **EXTERNAL EXPERIMENTAL DATA NOTICE** — Imported CSV datasets are treated as "
    "**unverified user-supplied measurements** until independently validated against "
    "accredited analytical reference methods (e.g., GC-MS). External labels are kept "
    "strictly separated from CANINEX synthetic reference baselines."
)

NOT_A_REPLACEMENT = (
    "CANINEX does not currently replace trained drug-detection dogs, Ion Mobility "
    "Spectrometry (IMS) field units, or certified forensic laboratory instruments. "
    "Real-world deployment requires validated hardware, reference gases, independent "
    "testing, and regulatory approval."
)
