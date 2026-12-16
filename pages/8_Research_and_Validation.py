"""CANINEX — Page 9: Research and Validation."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import streamlit as st

from utils.constants import APP_TITLE
from utils.disclaimers import CAPABILITY_LEVELS, GLOBAL_DISCLAIMER, NOT_A_REPLACEMENT
from utils.styling import apply_theme, card, render_hero, render_sidebar_brand, warning_banner

st.set_page_config(
    page_title=f"{APP_TITLE} — Research & Validation",
    page_icon="📚",
    layout="wide",
)
apply_theme()
render_sidebar_brand()

render_hero(
    "<strong>Research Background & Real-World Validation Framework</strong> — Scientific foundations, "
    "K9-alternative engineering challenges, and strict requirements before any field deployment.",
    badge_text="SCIENTIFIC RESEARCH",
)
warning_banner(GLOBAL_DISCLAIMER)

st.markdown("## 1. CANINEX Research Objectives")
st.write(
    "CANINEX investigates the software, signal-processing, and machine-learning architecture required "
    "for an intelligent chemical pattern-recognition system that could assist law enforcement and "
    "eventually serve as a technology-based alternative to trained drug-detection dogs in selected "
    "controlled screening tasks (luggage carousels, parcel lines, vehicle checks, storage lockers, and "
    "indoor checkpoints)."
)
card(CAPABILITY_LEVELS.replace("\n", "<br>"))

st.markdown("## 2. How Electronic-Nose & Trace-Detection Technologies Work")
c1, c2 = st.columns(2)
with c1:
    card(
        "**Electronic Noses (E-Noses) & VOC Pattern Recognition**<br><br>"
        "Unlike a single gas detector tuned to one molecule, an electronic nose combines an array of "
        "semi-selective sensors (such as metal-oxide semiconductors [MOx], electrochemical cells, "
        "photoionization detectors [PID], non-dispersive infrared [NDIR], and quartz crystal microbalance "
        "[QCM] transducers). Volatile organic compounds (VOCs) produce a multivariate response vector "
        "across the array, which statistical or ML models map to reference pattern classes."
    )
with c2:
    card(
        "**Established Field Technologies (IMS & GC-MS)**<br><br>"
        "Operational trace narcotics screening today relies primarily on **Ion Mobility Spectrometry (IMS)** "
        "swab units for rapid checkpoint screening and **Gas Chromatography–Mass Spectrometry (GC-MS)** in "
        "accredited forensic laboratories for confirmatory identification. E-nose arrays are comparatively "
        "low-cost and portable, but remain far more susceptible to ambient interferents, humidity swings, "
        "and sensor drift."
    )

st.markdown("## 3. K9 Detection Capabilities vs. Technological Replacement Challenges")
st.write(
    "Peer-reviewed studies of police drug-detection canines (e.g., Jezierski et al., 2014) highlight both "
    "their remarkable sensitivity in complex clutter and real operational limitations: handler cueing bias, "
    "fatigue over extended shifts, breed and training variability, thermal stress in vehicles, and high "
    "lifetime training/maintenance costs. Replacing K9 teams with an AI sensor platform faces steep "
    "scientific hurdles:"
)
card(
    "- **Trace Vapor Concentrations:** Many controlled substances have very low vapor pressure, meaning "
    "headspace concentrations may fall below the detection limits of low-cost chemoresistive sensors.\n"
    "- **Environmental Interference & Masking:** Real inspections occur alongside exhaust, perfumes, "
    "food, plastics, cleaning solvents, and wide temperature/humidity fluctuations.\n"
    "- **Sensor Drift & Aging:** MOx and polymer sensors drift over weeks and months, requiring drift-"
    "compensation models (Vergara et al., 2012) and periodic calibration.\n"
    "- **Out-of-Distribution (OOD) Safety:** Any field screener must abstain (`UNKNOWN` / `INCONCLUSIVE`) "
    "when encountering unfamiliar odors rather than hallucinating a drug match."
)

st.markdown("## 4. Real-World Validation Requirements")
st.write(
    "Moving from a software prototype like CANINEX to a deployable law-enforcement instrument requires:"
)
st.markdown(
    "1. **Physical Sensor Hardware & Controlled Vapor Generation:** Calibrated permeation tubes or standard "
    "reference gases under controlled flow, humidity, and temperature.\n"
    "2. **Accredited Ground-Truth Labeling:** Co-located GC-MS / IMS confirmation on every training and test sample.\n"
    "3. **Blind Multi-Site Field Trials:** Independent evaluation across diverse environments, seasons, "
    "and interferents with strict session-level holdouts.\n"
    "4. **False-Positive & Legal Governance:** Regulatory certification, evidentiary admissibility review, "
    "and standard operating procedures ensuring screening alerts trigger confirmatory testing—never automatic arrest."
)
warning_banner(NOT_A_REPLACEMENT)

st.markdown("## 5. Credible Scientific References")
st.markdown(
    "- Persaud, K., & Dodd, G. (1982). *Analysis of discrimination mechanisms in the mammalian olfactory system using a model nose.* **Nature**, 299(5881), 352–355.\n"
    "- Gardner, J. W., & Bartlett, P. N. (1994). *A brief history of electronic noses.* **Sensors and Actuators B: Chemical**, 18(1–3), 210–211.\n"
    "- Röck, F., Barsan, N., & Weimar, U. (2008). *Electronic nose: Current status and future trends.* **Chemical Reviews**, 108(2), 705–725.\n"
    "- Vergara, A., Vembu, S., Ayhan, T., Ryan, M. A., Homer, M. L., & Huerta, R. (2012). *Chemical gas sensor drift compensation using classifier ensembles.* **Sensors and Actuators B: Chemical**, 166–167, 320–329.\n"
    "- Eiceman, G. A., Karpas, Z., & Hill, H. H. Jr. (2013). *Ion Mobility Spectrometry* (3rd ed.). CRC Press.\n"
    "- Furton, K. G., & Myers, L. J. (2001). *The scientific foundation and efficacy of the use of canines as chemical detectors for explosives.* **Talanta**, 54(3), 487–500.\n"
    "- Jezierski, T., Adamkiewicz, E., Walczak, M., Sobczyńska, M., Górecka-Bruzda, A., Ensminger, J., & Papet, E. (2014). *Efficacy of drug detection by fully-trained police dogs varies by breed, training level, type of drug and search environment.* **Forensic Science International**, 237, 112–118.\n"
    "- Hendrycks, D., & Gimpel, K. (2017). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks.* **ICLR**.\n"
    "- Lee, B. K., et al. (2023). *A principal odor map unifies diverse tasks in human olfactory perception.* **Science**, 381(6661), 999–1006. *(Referenced for general digital-olfaction context only; CANINEX does not use real molecular odor models.)*"
)
