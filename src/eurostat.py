"""Download data from the Eurostat dissemination API.

Eurostat publishes its datasets in the JSON-stat 2.0 format: the observations
are stored as a flat dictionary ``{position: value}``, where the position is
the row-major index into the cartesian product of all dimensions (geo, time,
unit, ...). :func:`parse_jsonstat` turns that structure into a tidy
``pandas.DataFrame`` with one row per observation.

API documentation:
https://wikis.ec.europa.eu/display/EUROSTATHELP/API+Statistics+-+data+query
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# The 27 current EU member states (Eurostat uses "EL" for Greece).
EU27 = [
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR",
    "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO",
    "SE", "SI", "SK",
]


def parse_jsonstat(payload: dict) -> pd.DataFrame:
    """Convert a JSON-stat 2.0 dataset into a long-format DataFrame.

    Parameters
    ----------
    payload : dict
        Decoded JSON response from the Eurostat API.

    Returns
    -------
    pandas.DataFrame
        One column per dimension (category codes) plus a ``value`` column.
        Positions missing from ``payload["value"]`` (no observation) are NaN.
    """
    dim_ids = payload["id"]
    sizes = payload["size"]

    # For every dimension, the category codes ordered by their index.
    codes_per_dim = []
    for dim in dim_ids:
        index = payload["dimension"][dim]["category"]["index"]
        ordered = sorted(index, key=index.get)
        codes_per_dim.append(ordered)

    if [len(c) for c in codes_per_dim] != sizes:
        raise ValueError("Dimension sizes do not match the category lists.")

    rows = list(itertools.product(*codes_per_dim))  # row-major order
    values = np.full(len(rows), np.nan)
    for position, value in payload["value"].items():
        values[int(position)] = value

    frame = pd.DataFrame(rows, columns=dim_ids)
    frame["value"] = values
    return frame


def fetch_dataset(dataset: str, params: dict, timeout: int = 60) -> pd.DataFrame:
    """Download one Eurostat dataset, filtered by ``params``.

    ``params`` maps dimension names to a code or a list of codes,
    e.g. ``{"geo": ["BG", "DE"], "unit": "EUR"}``.
    """
    response = requests.get(f"{BASE_URL}/{dataset}", params=params, timeout=timeout)
    response.raise_for_status()
    return parse_jsonstat(response.json())


def _cached(name: str, download, refresh: bool) -> pd.DataFrame:
    """Return ``data/raw/<name>.csv`` if it exists, otherwise download and save it."""
    path = RAW_DIR / f"{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    frame = download()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def _year_range(start: int, end: int) -> list[str]:
    return [str(year) for year in range(start, end + 1)]


def get_average_salary(start: int = 2010, end: int = 2025, refresh: bool = False) -> pd.DataFrame:
    """Average full-time adjusted salary per employee, in EUR (``nama_10_fte``)."""
    params = {"geo": EU27, "unit": "EUR", "time": _year_range(start, end)}
    return _cached("eurostat_salary", lambda: fetch_dataset("nama_10_fte", params), refresh)


def get_average_salary_national(start: int = 2010, end: int = 2025, refresh: bool = False) -> pd.DataFrame:
    """Average full-time adjusted salary in national currency (``nama_10_fte``).

    Needed for *real* wage growth: deflating EUR salaries by a national price
    index would mix inflation with exchange-rate movements in the countries
    outside the euro area.
    """
    params = {"geo": EU27, "unit": "NAC", "time": _year_range(start, end)}
    return _cached("eurostat_salary_nac", lambda: fetch_dataset("nama_10_fte", params), refresh)


def get_hicp_index(start: int = 2010, end: int = 2025, refresh: bool = False) -> pd.DataFrame:
    """All-items HICP, annual average index, 2015 = 100 (``prc_hicp_aind``)."""
    params = {
        "geo": EU27,
        "unit": "INX_A_AVG",
        "coicop": "CP00",
        "time": _year_range(start, end),
    }
    return _cached("eurostat_hicp", lambda: fetch_dataset("prc_hicp_aind", params), refresh)


def get_price_level_index(start: int = 2010, end: int = 2025, refresh: bool = False) -> pd.DataFrame:
    """Price level index of household consumption, EU27 = 100 (``prc_ppp_ind``).

    Used to compare the cost of living *between* countries in a given year,
    while the HICP measures price changes *over time* within one country.
    """
    params = {
        "geo": EU27,
        "na_item": "PLI_EU27_2020",
        "ppp_cat": "A01",  # actual individual consumption
        "time": _year_range(start, end),
    }
    return _cached("eurostat_price_level", lambda: fetch_dataset("prc_ppp_ind", params), refresh)


def download_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Download (or load from cache) every Eurostat dataset used in the project."""
    return {
        "salary": get_average_salary(refresh=refresh),
        "salary_nac": get_average_salary_national(refresh=refresh),
        "hicp": get_hicp_index(refresh=refresh),
        "price_level": get_price_level_index(refresh=refresh),
    }


if __name__ == "__main__":
    for name, frame in download_all(refresh=True).items():
        print(f"{name}: {len(frame)} rows, {frame['value'].notna().sum()} observations")
