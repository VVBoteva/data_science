"""Tests for src.cleaning."""

import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    COUNTRY_NAMES,
    EUROSTAT_TO_ISO3,
    clean_eurostat,
    clean_worldbank,
    eurostat_to_iso3,
)


def test_mapping_covers_eu27_one_to_one():
    assert len(EUROSTAT_TO_ISO3) == 27
    assert set(EUROSTAT_TO_ISO3.values()) == set(COUNTRY_NAMES)


def test_greece_uses_eurostat_code():
    assert eurostat_to_iso3(pd.Series(["EL"])).item() == "GRC"


def test_unknown_code_raises():
    with pytest.raises(KeyError):
        eurostat_to_iso3(pd.Series(["BG", "XX"]))


def test_clean_eurostat_drops_missing_and_renames():
    raw = pd.DataFrame(
        {
            "unit": ["EUR", "EUR", "EUR"],
            "geo": ["BG", "BG", "EL"],
            "time": [2011, 2010, 2010],
            "value": [5000.0, None, 20000.0],
        }
    )
    out = clean_eurostat(raw, "salary_eur")
    assert list(out.columns) == ["iso3", "year", "salary_eur"]
    assert out[["iso3", "year"]].values.tolist() == [["BGR", 2011], ["GRC", 2010]]


def test_clean_eurostat_rejects_mixed_units():
    raw = pd.DataFrame(
        {"unit": ["EUR", "NAC"], "geo": ["BG", "BG"], "time": [2010, 2010], "value": [1.0, 2.0]}
    )
    with pytest.raises(ValueError):
        clean_eurostat(raw, "salary_eur")


def test_clean_worldbank_rejects_non_eu_country():
    raw = pd.DataFrame({"iso3": ["USA"], "year": [2010], "value": [1.0]})
    with pytest.raises(KeyError):
        clean_worldbank(raw, "gdp_pc_ppp")


def test_correct_level_break_removes_excess_jump():
    from src.cleaning import correct_level_break

    # 10 % growth every year, plus a 20 % one-off jump in 2018.
    values = 100 * 1.1 ** np.arange(6)
    values[3:] *= 1.2
    series = pd.Series(values, index=range(2015, 2021))
    corrected, factor = correct_level_break(series, 2018)
    assert factor == pytest.approx(1.2)
    np.testing.assert_allclose(corrected / corrected.shift(1) - 1, [np.nan] + [0.1] * 5)
