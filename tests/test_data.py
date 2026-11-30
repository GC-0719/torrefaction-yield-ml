"""Invariants of the cleaned modelling table (rebuilt from data/raw, nothing read from data/processed)."""
import pandas as pd
import pytest

from torrefy import config as C
from torrefy import data


@pytest.fixture(scope="module")
def clean():
    return data.clean(data.load_raw())[0]


def test_size(clean):
    assert len(clean) == 434
    assert clean[C.GROUP].nunique() == 62
    assert clean["source"].value_counts().to_dict() == {"original": 309, "literature additions": 125}


def test_original_rows_unchanged_by_additions(clean):
    cols = C.FEATURES + [C.TARGET]
    alone = data.clean(data.load_raw(additions=False))[0][cols]
    merged = clean.loc[clean["source"] == "original", cols]

    def key(d):
        return d.sort_values(cols).reset_index(drop=True)

    pd.testing.assert_frame_equal(key(alone), key(merged))


def test_ranges(clean):
    assert clean[C.TARGET].notna().all()
    assert (clean["torrefaction_time_min"] > 0).all()
    lo, hi = C.TEMP_RANGE
    assert clean["torrefaction_temp"].between(lo, hi).all()
    assert clean[C.TARGET].between(0, 100).all()


def test_feedstock_properties_constant_within_series(clean):
    for col in ["volatile_carbon", "fixed_carbon", "ash", "higher_heating_value"]:
        assert (clean.groupby(C.GROUP)[col].nunique() <= 1).all(), col


def test_no_non_forest_feedstocks(clean):
    assert not clean["biomass"].str.contains(C.NON_FOREST, case=False, na=False).any()
