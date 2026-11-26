"""Load the literature dataset, clean it, and save the modelling table."""
import re

import numpy as np
import pandas as pd

from . import config as C

NUMERIC = [
    "moisture_content", "cellulose", "hemicellulose", "lignin", "extractives",
    "volatile_carbon", "fixed_carbon", "ash", "C", "H", "N", "S", "O",
    "higher_heating_value", "torrefaction_time_min", "torrefaction_temp",
    "heating_rate", "particle_size_mm", "solid_yield",
]

# Ordered: first match wins.
SPECIES = [
    ("bark", "bark"),
    ("stump", "spruce stump"),
    ("logging residue|forest residue", "logging residue"),
    ("sawdust", "sawdust"),
    ("eucalyptus", "eucalyptus"),
    ("leucaena", "leucaena"),
    ("rubber", "rubberwood"),
    ("poplar", "poplar"),
    ("fir|cypress", "fir/cypress"),
    ("spruce", "spruce"),
    ("pine", "pine"),
    ("softwood|larch", "softwood mix"),
    ("hardwood|oak|birch|maple|chestnut", "hardwood"),
    ("pellet|wood chip", "wood pellet/chip"),
]


def _species(name: str) -> str:
    name = name.lower().replace("incl. bark", "")  # "poplar chips incl. bark" is poplar
    for pattern, label in SPECIES:
        if re.search(pattern, name):
            return label
    return "other wood"


def load_raw(additions: bool = C.USE_ADDITIONS) -> pd.DataFrame:
    """The original dataset, plus the literature additions when `additions` (tagged in `source`)."""
    df = pd.read_csv(C.RAW_CSV, encoding="utf-8", encoding_errors="replace").assign(source="original")
    if additions:
        extra = pd.read_csv(C.ADDITIONS_CSV).assign(source="literature additions")
        df = pd.concat([df, extra], ignore_index=True)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return the cleaned table and a human-readable log of every change."""
    log = [f"raw rows: {len(df)}" + (f" ({df['source'].value_counts().to_dict()})" if "source" in df else "")]
    df = df.drop(columns=df.columns[0]).copy()
    df["biomass"] = df["biomass"].str.strip()

    # Numeric parsing: strip junk such as '51.21�' and '<0.05' rather than losing the value.
    for col in NUMERIC:
        raw = df[col]
        parsed = pd.to_numeric(raw.astype(str).str.replace(r"[^0-9.\-eE]", "", regex=True), errors="coerce")
        changed = raw.notna() & pd.to_numeric(raw, errors="coerce").isna() & parsed.notna()
        if changed.any():
            log.append(f"{col}: parsed {sorted(raw[changed].unique())} -> {sorted(parsed[changed].unique())}")
        df[col] = parsed

    dupes = df.duplicated()
    df = df[~dupes]
    log.append(f"dropped exact duplicate rows: {dupes.sum()}")

    non_forest = df["biomass"].str.lower().str.contains(C.NON_FOREST)
    log.append(f"dropped non-forest rows: {non_forest.sum()} {sorted(df.loc[non_forest, 'biomass'].unique())}")
    df = df[~non_forest]

    lo, hi = C.TEMP_RANGE
    out_temp = ~df["torrefaction_temp"].between(lo, hi)
    log.append(f"dropped rows with temperature missing or outside {lo}-{hi} °C "
               f"(raw-feedstock references / pyrolysis): {out_temp.sum()}")
    df = df[~out_temp]

    no_time = ~(df["torrefaction_time_min"] > 0)
    log.append(f"dropped rows without a hold time (missing, or 0 min = ramp only): {no_time.sum()}")
    df = df[~no_time]

    # HHV reported in GJ/kg in a few sources.
    gj = df["higher_heating_value"] < 1
    df.loc[gj, "higher_heating_value"] *= 1000
    log.append(f"higher_heating_value: converted {gj.sum()} values from GJ/kg to MJ/kg")

    # A series = one raw feedstock from one source (name + lignocellulosic composition).
    key = df[["cellulose", "hemicellulose", "lignin"]].round(2).fillna(-1).astype(str).agg("|".join, axis=1)
    df[C.GROUP] = pd.factorize(df["biomass"] + "|" + key)[0]

    # Some series list each run twice: once with raw-feedstock proximate/HHV and once with the
    # torrefied product's values in the same columns. Product values track the yield, so they
    # leak the target. Keep the twin closest to raw (lowest HHV).
    df = df.sort_values("higher_heating_value", kind="stable")
    twins = df.duplicated([C.GROUP, "torrefaction_temp", "torrefaction_time_min", C.TARGET])
    df = df[~twins].sort_index()
    log.append(f"dropped product-property twin rows (same series, conditions and yield): {twins.sum()}")

    # Feedstock properties must be constant within a series; where they vary they are product
    # properties, so use the row closest to raw for the whole series.
    props = ["volatile_carbon", "fixed_carbon", "ash", "higher_heating_value"]
    fixed = []
    for _, g in df.groupby(C.GROUP):
        if g[props].nunique().max() > 1:
            ref = g.loc[g["higher_heating_value"].idxmin(), props] if g["higher_heating_value"].notna().any() else g[props].iloc[0]
            df.loc[g.index, props] = ref.to_numpy()
            fixed.append(f"{g['biomass'].iloc[0]} ({len(g)} rows)")
    log.append(f"series with varying feedstock proximate/HHV made constant: {len(fixed)} -> {fixed}")

    bad_lignin = df["lignin"] > 45
    df.loc[bad_lignin, "lignin"] = np.nan
    log.append(f"lignin > 45 % set missing: {bad_lignin.sum()}")
    comp_sum = df[["cellulose", "hemicellulose", "lignin"]].sum(axis=1, min_count=3)
    bad_sum = comp_sum > 105
    df.loc[bad_sum, ["cellulose", "hemicellulose", "lignin"]] = np.nan
    log.append(f"cellulose+hemicellulose+lignin > 105 % set missing: {bad_sum.sum()}")

    bad_h = df["H"] < 3
    bad_n = df["N"] > 3
    df.loc[bad_h, "H"] = np.nan
    df.loc[bad_n, "N"] = np.nan
    log.append(f"H < 3 % set missing: {bad_h.sum()}; N > 3 % set missing: {bad_n.sum()}")

    # Proximate analysis on dry basis sums to 100.
    fill_vm = df["volatile_carbon"].isna() & df["fixed_carbon"].notna() & df["ash"].notna()
    df.loc[fill_vm, "volatile_carbon"] = 100 - df.loc[fill_vm, "fixed_carbon"] - df.loc[fill_vm, "ash"]
    log.append(f"volatile matter derived as 100 - FC - ash: {fill_vm.sum()}")

    df["feedstock_species"] = df["biomass"].map(_species)
    add_features(df)

    dupes = df.duplicated(subset=C.FEATURES + [C.TARGET])
    df = df[~dupes].reset_index(drop=True)
    log.append(f"dropped duplicate modelling rows (same inputs and yield): {dupes.sum()}")
    if "source" in df:
        log.append(f"final rows by source: {df['source'].value_counts().to_dict()}; series by source: "
                   f"{df.groupby('source')[C.GROUP].nunique().to_dict()}")
    log.append(f"final rows: {len(df)}; feedstock samples: {df[C.GROUP].nunique()}; "
               f"species groups: {df['feedstock_species'].nunique()}")
    return df, log


def add_features(df: pd.DataFrame) -> None:
    """Row-wise engineered features (no fitting, so no leakage)."""
    df["log_time"] = np.log10(df["torrefaction_time_min"].where(df["torrefaction_time_min"] > 0))
    # Overend-Chornet severity: log10 R0 = log10(t * exp((T - 100) / 14.75)), t in min, T in °C.
    df["severity"] = df["log_time"] + (df["torrefaction_temp"] - 100) / 14.75 / np.log(10)
    df["log_particle"] = np.log10(df["particle_size_mm"].where(df["particle_size_mm"] > 0))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    cols = C.FEATURES + [C.TARGET]
    s = df[cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    s.insert(1, "missing", len(df) - s["count"])
    return s.round(2)


def load_clean() -> pd.DataFrame:
    return pd.read_csv(C.CLEAN_CSV)


def xyg(df: pd.DataFrame):
    return df[C.FEATURES], df[C.TARGET], df[C.GROUP]


def run() -> pd.DataFrame:
    df, log = clean(load_raw())
    C.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CLEAN_CSV, index=False)
    (C.RESULTS / "cleaning_log.txt").write_text("\n".join(log) + "\n")
    summ = summary(df)
    summ.to_csv(C.RESULTS / "data_summary.csv")
    df["feedstock_species"].value_counts().to_csv(C.RESULTS / "species_counts.csv")
    print("\n".join(log))
    print(summ.to_string())
    return df
