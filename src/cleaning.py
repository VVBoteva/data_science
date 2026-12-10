"""Clean and harmonise the raw Eurostat and World Bank downloads.

Every cleaning function returns a tidy table with the same key columns,

    ``iso3``  ISO 3166-1 alpha-3 country code (the World Bank convention)
    ``year``  integer calendar year

plus one column per variable, so the sources can be joined on
``(iso3, year)`` in :mod:`src.merge`.

Decisions taken here (documented in the notebook as well):

* **Country codes.** Eurostat uses ISO alpha-2 codes, except for Greece,
  which is ``EL`` instead of the ISO code ``GR``. All codes are mapped to
  alpha-3 with an explicit table rather than a library, so the mapping is
  visible and testable.
* **Netherlands.** Eurostat publishes no average full-time adjusted salary
  for the Netherlands (``nama_10_fte``). It is kept in the tables with a
  missing salary and dropped only where a salary is needed.
* **2025.** Price level indices for 2025 are not yet published, so wages in
  purchasing-power terms end in 2024.
"""

from __future__ import annotations

import pandas as pd

# Eurostat code -> ISO 3166-1 alpha-3, for the EU27.
EUROSTAT_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "BG": "BGR", "CY": "CYP", "CZ": "CZE",
    "DE": "DEU", "DK": "DNK", "EE": "EST", "EL": "GRC", "ES": "ESP",
    "FI": "FIN", "FR": "FRA", "HR": "HRV", "HU": "HUN", "IE": "IRL",
    "IT": "ITA", "LT": "LTU", "LU": "LUX", "LV": "LVA", "MT": "MLT",
    "NL": "NLD", "PL": "POL", "PT": "PRT", "RO": "ROU", "SE": "SWE",
    "SI": "SVN", "SK": "SVK",
}

COUNTRY_NAMES = {
    "AUT": "Austria", "BEL": "Belgium", "BGR": "Bulgaria", "CYP": "Cyprus",
    "CZE": "Czechia", "DEU": "Germany", "DNK": "Denmark", "EST": "Estonia",
    "GRC": "Greece", "ESP": "Spain", "FIN": "Finland", "FRA": "France",
    "HRV": "Croatia", "HUN": "Hungary", "IRL": "Ireland", "ITA": "Italy",
    "LTU": "Lithuania", "LUX": "Luxembourg", "LVA": "Latvia", "MLT": "Malta",
    "NLD": "Netherlands", "POL": "Poland", "PRT": "Portugal", "ROU": "Romania",
    "SWE": "Sweden", "SVN": "Slovenia", "SVK": "Slovakia",
}


def eurostat_to_iso3(codes: pd.Series) -> pd.Series:
    """Map Eurostat country codes to ISO alpha-3; raise on unknown codes."""
    mapped = codes.map(EUROSTAT_TO_ISO3)
    unknown = sorted(codes[mapped.isna()].unique())
    if unknown:
        raise KeyError(f"No ISO3 mapping for Eurostat codes: {unknown}")
    return mapped


def clean_eurostat(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """Reduce a parsed Eurostat table to ``iso3, year, <name>``.

    The non-key dimensions (unit, coicop, ...) were fixed in the download
    query, so each must have a single value; this is checked rather than
    assumed, to catch a changed query silently mixing units.
    """
    fixed_dims = [c for c in raw.columns if c not in ("geo", "time", "value")]
    for dim in fixed_dims:
        if raw[dim].nunique() != 1:
            raise ValueError(f"{name}: dimension '{dim}' has several values")

    return (
        pd.DataFrame(
            {
                "iso3": eurostat_to_iso3(raw["geo"]),
                "year": raw["time"].astype(int),
                name: pd.to_numeric(raw["value"]),
            }
        )
        .dropna(subset=[name])
        .sort_values(["iso3", "year"], ignore_index=True)
    )


def clean_worldbank(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """Reduce a World Bank indicator table to ``iso3, year, <name>``."""
    unknown = sorted(set(raw["iso3"]) - set(COUNTRY_NAMES))
    if unknown:
        raise KeyError(f"{name}: unexpected country codes {unknown}")

    return (
        raw.rename(columns={"value": name})
        .assign(year=lambda d: d["year"].astype(int))
        .dropna(subset=[name])
        .loc[:, ["iso3", "year", name]]
        .sort_values(["iso3", "year"], ignore_index=True)
    )


def clean_all(eurostat_raw: dict[str, pd.DataFrame], worldbank_raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean every raw table.

    ``eurostat_raw`` and ``worldbank_raw`` are the dictionaries returned by
    ``src.eurostat.download_all`` and ``src.worldbank.download_all``.
    Variable names follow the dictionary keys, with Eurostat's renamed to
    be explicit about units.
    """
    eurostat_names = {
        "salary": "salary_eur",       # average full-time adjusted salary, EUR
        "salary_nac": "salary_nac",   # the same, in national currency
        "hicp": "hicp",               # consumer price index, 2015 = 100
        "price_level": "price_level",  # price level index, EU27 = 100
    }
    cleaned = {
        eurostat_names[key]: clean_eurostat(frame, eurostat_names[key])
        for key, frame in eurostat_raw.items()
    }
    cleaned.update(
        {key: clean_worldbank(frame, key) for key, frame in worldbank_raw.items()}
    )
    return cleaned


def correct_level_break(series: pd.Series, break_year: int) -> tuple[pd.Series, float]:
    """Remove a one-off level shift (statistical break) from a yearly series.

    The growth in ``break_year`` is compared with the average growth of the
    neighbouring years; the excess factor
        f = (1 + g_break) / (1 + mean(g_{break-1}, g_{break+1}))
    is attributed to the break, and every value from ``break_year`` on is
    divided by f. Returns the corrected series and f.
    """
    growth = series / series.shift(1) - 1
    normal = growth[[break_year - 1, break_year + 1]].mean()
    factor = float((1 + growth[break_year]) / (1 + normal))
    corrected = series.copy()
    corrected[corrected.index >= break_year] /= factor
    return corrected, factor
