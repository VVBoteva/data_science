"""Offline tests of the API clients: parsing and pagination, with no network access."""

import numpy as np
import pytest

from src import worldbank
from src.eurostat import parse_jsonstat


def jsonstat(values: dict) -> dict:
    """A 2 x 3 JSON-stat dataset: geo (BG, DE) x time (2010-2012)."""
    return {
        "id": ["geo", "time"],
        "size": [2, 3],
        "dimension": {
            "geo": {"category": {"index": {"DE": 1, "BG": 0}}},
            "time": {"category": {"index": {"2010": 0, "2011": 1, "2012": 2}}},
        },
        "value": values,
    }


def test_parse_jsonstat_uses_row_major_order():
    frame = parse_jsonstat(jsonstat({"0": 1.0, "2": 3.0, "4": 5.0}))
    assert list(frame.columns) == ["geo", "time", "value"]
    assert frame["geo"].tolist() == ["BG"] * 3 + ["DE"] * 3
    assert frame["time"].tolist() == ["2010", "2011", "2012"] * 2
    np.testing.assert_array_equal(frame["value"], [1.0, np.nan, 3.0, np.nan, 5.0, np.nan])


def test_parse_jsonstat_rejects_inconsistent_sizes():
    payload = jsonstat({})
    payload["size"] = [2, 2]
    with pytest.raises(ValueError):
        parse_jsonstat(payload)


def test_worldbank_follows_pagination(monkeypatch):
    def record(iso3, year, value):
        return {"countryiso3code": iso3, "date": str(year), "value": value}

    pages = {
        1: [{"pages": 2}, [record("DEU", 2011, 2.0), record("BGR", 2010, None)]],
        2: [{"pages": 2}, [record("DEU", 2010, 1.0)]],
    }
    monkeypatch.setattr(worldbank, "_get_json", lambda url, params: pages[params["page"]])
    frame = worldbank.fetch_indicator("X", countries=["BGR", "DEU"])
    assert frame[["iso3", "year"]].values.tolist() == [["BGR", 2010], ["DEU", 2010], ["DEU", 2011]]
    assert np.isnan(frame["value"].iloc[0])


def test_worldbank_error_payload_raises(monkeypatch):
    monkeypatch.setattr(worldbank, "_get_json", lambda url, params: [{"message": "invalid indicator"}])
    with pytest.raises(ValueError):
        worldbank.fetch_indicator("X", countries=["BGR"])
