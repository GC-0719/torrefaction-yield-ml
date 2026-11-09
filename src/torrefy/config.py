"""Project-wide settings: paths, seed, features, CV."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "forest_biomass.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "forest_clean.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_REPEATS = 5

TARGET = "solid_yield"
GROUP = "feedstock_id"  # identical-composition sample; unit for GroupKFold

# Inputs listed in the proposal: process conditions, proximate analysis,
# lignocellulosic composition and HHV.
FEATURES = [
    "torrefaction_temp",
    "torrefaction_time_min",
    "volatile_carbon",
    "fixed_carbon",
    "ash",
    "cellulose",
    "hemicellulose",
    "lignin",
    "higher_heating_value",
]

FEATURE_LABELS = {
    "torrefaction_temp": "Temperature (°C)",
    "torrefaction_time_min": "Residence time (min)",
    "volatile_carbon": "Volatile matter (%)",
    "fixed_carbon": "Fixed carbon (%)",
    "ash": "Ash (%)",
    "cellulose": "Cellulose (%)",
    "hemicellulose": "Hemicellulose (%)",
    "lignin": "Lignin (%)",
    "higher_heating_value": "HHV (MJ/kg)",
    "log_time": "log10 residence time",
    "severity": "Severity log10 R0",
    "log_particle": "log10 particle size",
    "solid_yield": "Solid yield (%)",
}

# Yield can only fall as temperature, time or severity rise (used for monotone constraints).
DECREASING = {"torrefaction_temp", "torrefaction_time_min", "log_time", "severity"}
# Constrained by default where it costs ~nothing in accuracy (see results/feature_study.csv);
# sklearn's constrained RF/ExtraTrees lose too much (CV R2 0.73 -> 0.60).
MONOTONE_BY_DEFAULT = {"LightGBM", "XGBoost"}
# Reference model for unseen feedstocks: best grouped-CV result in the feature study.
PROCESS_ONLY = ["torrefaction_temp", "torrefaction_time_min"]

# Feedstocks that are not forest residues (dropped).
NON_FOREST = r"bamboo|laminaria|corn"

# Torrefaction window; rows outside it are raw-feedstock references or pyrolysis.
TEMP_RANGE = (150, 350)
