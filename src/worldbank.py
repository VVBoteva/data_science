"""Download indicators from the World Bank Indicators API (v2).

The API returns JSON as a two-element list ``[metadata, records]``; results
are paginated, so :func:`fetch_indicator` follows all pages. The API is
occasionally unreliable (empty or non-JSON responses), so requests are
retried with an increasing delay.

Country codes are ISO 3166-1 alpha-3 (e.g. ``BGR``), unlike Eurostat, which
uses alpha-2 codes (e.g. ``BG``, and ``EL`` for Greece). They are kept as
downloaded here and harmonised during cleaning.

API documentation:
https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.worldbank.org/v2"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

EU27_ISO3 = [
    "AUT", "BEL", "BGR", "CYP", "CZE", "DEU", "DNK", "EST", "GRC", "ESP",
    "FIN", "FRA", "HRV", "HUN", "IRL", "ITA", "LTU", "LUX", "LVA", "MLT",
    "NLD", "POL", "PRT", "ROU", "SWE", "SVN", "SVK",
]

INDICATORS = {
    "gdp_pc_ppp": "NY.GDP.PCAP.PP.KD",  # GDP per capita, PPP (constant 2021 int. $)
    "unemployment": "SL.UEM.TOTL.ZS",   # Unemployment, % of labour force (ILO)
    "population": "SP.POP.TOTL",        # Population, total
}


def _get_json(url: str, params: dict, retries: int = 4, timeout: int = 60):
    """GET ``url`` and decode JSON, retrying with exponential back-off."""
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_indicator(
    indicator: str,
    countries: list[str] = EU27_ISO3,
    start: int = 2010,
    end: int = 2025,
) -> pd.DataFrame:
    """Download one indicator for ``countries`` between ``start`` and ``end``.

    Returns a long DataFrame with columns ``iso3``, ``year``, ``value``.
    Years without data have ``value`` NaN.
    """
    url = f"{BASE_URL}/country/{';'.join(countries)}/indicator/{indicator}"
    params = {"format": "json", "date": f"{start}:{end}", "per_page": 1000, "page": 1}

    records = []
    while True:
        payload = _get_json(url, params)
        if len(payload) < 2 or payload[1] is None:
            # A one-element list is the API's way of reporting an error.
            raise ValueError(f"World Bank API error for {indicator}: {payload[0]}")
        meta, page_records = payload
        records.extend(page_records)
        if params["page"] >= meta["pages"]:
            break
        params["page"] += 1

    frame = pd.DataFrame(
        {
            "iso3": [r["countryiso3code"] for r in records],
            "year": [int(r["date"]) for r in records],
            "value": [r["value"] for r in records],
        }
    )
    frame["value"] = pd.to_numeric(frame["value"])
    return frame.sort_values(["iso3", "year"], ignore_index=True)


def get_indicator(name: str, refresh: bool = False) -> pd.DataFrame:
    """Return the indicator ``name`` (a key of ``INDICATORS``), cached in data/raw."""
    path = RAW_DIR / f"worldbank_{name}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    frame = fetch_indicator(INDICATORS[name])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def download_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Download (or load from cache) every World Bank indicator used in the project."""
    return {name: get_indicator(name, refresh=refresh) for name in INDICATORS}


if __name__ == "__main__":
    for name, frame in download_all(refresh=True).items():
        print(f"{name}: {len(frame)} rows, {frame['value'].notna().sum()} observations")
