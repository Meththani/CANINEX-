"""Law-enforcement screening scenario definitions for CANINEX."""
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ScreeningScenario:
    key: str
    code: str
    name: str
    short_label: str
    description: str
    k9_alternative_rationale: str
    environments: Tuple[str, ...]
    humidity_range: Tuple[float, float]
    temperature_range: Tuple[float, float]
    interference_range: Tuple[float, float]
    noise_range: Tuple[float, float]
    default_humidity: float
    default_temperature: float
    default_interference: float
    default_noise: float
    default_duration_s: float
    interference_sources: str


SCENARIOS: Dict[str, ScreeningScenario] = {
    "airport_luggage": ScreeningScenario(
        key="airport_luggage",
        code="SCENARIO-A",
        name="Airport Inspection",
        short_label="Airport Luggage",
        description=(
            "Simulates non-intrusive headspace screening of checked and carry-on "
            "luggage along an airport security or customs inspection line."
        ),
        k9_alternative_rationale=(
            "Supports continuous baggage-carousel coverage without canine shift "
            "fatigue, handler bottlenecks, or distraction in crowded terminals."
        ),
        environments=(
            "airport_baggage_carousel",
            "airport_xray_belt",
            "airport_customs_bench",
        ),
        humidity_range=(25.0, 60.0),
        temperature_range=(18.0, 26.0),
        interference_range=(0.05, 0.35),
        noise_range=(0.12, 0.38),
        default_humidity=42.0,
        default_temperature=21.5,
        default_interference=0.15,
        default_noise=0.20,
        default_duration_s=12.0,
        interference_sources="Plastics, luggage fabrics, cosmetics, perfumes, terminal HVAC airflow",
    ),
    "vehicle_inspection": ScreeningScenario(
        key="vehicle_inspection",
        code="SCENARIO-B",
        name="Vehicle Inspection",
        short_label="Vehicle Inspection",
        description=(
            "Simulates roadside checkpoint or border screening of vehicle cabins, "
            "trunks, and cargo compartments under wide outdoor thermal swings."
        ),
        k9_alternative_rationale=(
            "Reduces canine exposure to roadside traffic hazards, extreme asphalt "
            "heat, fuel vapors, and potential toxic contact hazards."
        ),
        environments=(
            "vehicle_cabin",
            "vehicle_trunk",
            "vehicle_cargo_bay",
        ),
        humidity_range=(15.0, 85.0),
        temperature_range=(-2.0, 42.0),
        interference_range=(0.12, 0.50),
        noise_range=(0.18, 0.52),
        default_humidity=52.0,
        default_temperature=26.0,
        default_interference=0.28,
        default_noise=0.28,
        default_duration_s=14.0,
        interference_sources="Fuel/exhaust hydrocarbons, upholstery VOCs, air fresheners, wind gusts",
    ),
    "parcel_inspection": ScreeningScenario(
        key="parcel_inspection",
        code="SCENARIO-C",
        name="Parcel Inspection",
        short_label="Parcel & Package",
        description=(
            "Simulates enclosed chamber or conveyor-hood screening of postal parcels "
            "and courier packages in sorting centers."
        ),
        k9_alternative_rationale=(
            "Enables high-throughput automated pre-screening of mail streams with "
            "standardized sampling time and auditable digital logs."
        ),
        environments=(
            "postal_sorting_line",
            "courier_intake_desk",
            "bonded_mail_cage",
        ),
        humidity_range=(30.0, 65.0),
        temperature_range=(15.0, 28.0),
        interference_range=(0.05, 0.32),
        noise_range=(0.10, 0.36),
        default_humidity=46.0,
        default_temperature=20.5,
        default_interference=0.14,
        default_noise=0.18,
        default_duration_s=10.0,
        interference_sources="Cardboard, packing tape adhesives, printing inks, masking aromatics",
    ),
    "storage_facility": ScreeningScenario(
        key="storage_facility",
        code="SCENARIO-D",
        name="Storage Facility Inspection",
        short_label="Storage Facility",
        description=(
            "Simulates controlled screening of storage lockers, warehouse bays, and "
            "freight containers during warrant or customs inspections."
        ),
        k9_alternative_rationale=(
            "Allows systematic multi-point environmental logging across large "
            "warehouses without requiring multiple specialized K9 teams on standby."
        ),
        environments=(
            "warehouse_bay",
            "storage_locker",
            "shipping_container_interior",
        ),
        humidity_range=(20.0, 88.0),
        temperature_range=(5.0, 38.0),
        interference_range=(0.08, 0.45),
        noise_range=(0.14, 0.48),
        default_humidity=60.0,
        default_temperature=19.0,
        default_interference=0.22,
        default_noise=0.24,
        default_duration_s=15.0,
        interference_sources="Industrial solvents, dampness/mold, wood pallets, dust particulates",
    ),
    "indoor_inspection": ScreeningScenario(
        key="indoor_inspection",
        code="SCENARIO-E",
        name="Indoor Inspection",
        short_label="Indoor Inspection",
        description=(
            "Simulates controlled indoor screening inside inspection rooms, "
            "evidence intake booths, or facility corridors."
        ),
        k9_alternative_rationale=(
            "Provides calibrated baseline comparisons and repeatable indoor sweeps "
            "with lower ambient variance than open-field searches."
        ),
        environments=(
            "indoor_room",
            "hallway_checkpoint",
            "evidence_intake_booth",
        ),
        humidity_range=(30.0, 65.0),
        temperature_range=(18.0, 25.0),
        interference_range=(0.03, 0.25),
        noise_range=(0.08, 0.30),
        default_humidity=45.0,
        default_temperature=22.0,
        default_interference=0.10,
        default_noise=0.15,
        default_duration_s=12.0,
        interference_sources="Surface cleaners, HVAC circulation, building materials",
    ),
}

SCENARIO_KEYS = tuple(SCENARIOS.keys())
ALL_SCENARIO_ENVIRONMENTS = tuple(
    env for sc in SCENARIOS.values() for env in sc.environments
)


def get_scenario(key: str) -> ScreeningScenario:
    if key not in SCENARIOS:
        raise ValueError(f"Unknown CANINEX scenario '{key}'. Expected one of {SCENARIO_KEYS}.")
    return SCENARIOS[key]
