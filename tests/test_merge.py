"""Tests for src.merge."""

import pandas as pd
import pytest

from src.cleaning import COUNTRY_NAMES
from src.merge import YEARS, build_panel, validate_panel


def _cleaned(salary_rows):
    return {"salary_eur": pd.DataFrame(salary_rows, columns=["iso3", "year", "salary_eur"])}


def test_panel_is_full_grid_even_when_source_is_sparse():
    panel = build_panel(_cleaned([["BGR", 2010, 4567.0]]))
    assert len(panel) == len(COUNTRY_NAMES) * len(YEARS)
    assert panel["salary_eur"].notna().sum() == 1
    assert panel.loc[panel["iso3"] == "BGR", "country"].iloc[0] == "Bulgaria"


def test_outer_join_keeps_rows_missing_in_one_source():
    cleaned = _cleaned([["BGR", 2010, 4567.0]])
    cleaned["hicp"] = pd.DataFrame({"iso3": ["DEU"], "year": [2010], "hicp": [92.7]})
    panel = build_panel(cleaned).set_index(["iso3", "year"])
    assert panel.loc[("BGR", 2010), "salary_eur"] == 4567.0
    assert panel.loc[("DEU", 2010), "hicp"] == 92.7


def test_validate_rejects_impossible_values():
    panel = pd.DataFrame(
        {
            "iso3": ["BGR"], "year": [2010], "salary_eur": [1.0], "salary_nac": [1.0], "hicp": [100.0],
            "price_level": [50.0], "gdp_pc_ppp": [1.0], "unemployment": [120.0],
            "population": [1.0],
        }
    )
    with pytest.raises(ValueError, match="unemployment"):
        validate_panel(panel)
