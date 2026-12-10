"""Merge the cleaned sources into one country-year panel and validate it.

The panel has one row per ``(iso3, year)`` for the EU27 and 2010-2025.
It is built with an *outer* join, so a gap in one source never silently
removes data from another; missing values are reported by
:func:`coverage_report` and handled explicitly in the analysis.

:func:`validate_panel` runs two kinds of checks:

* **hard checks** (structure and physically possible values), which raise
  ``ValueError`` because the data cannot be used if they fail;
* **soft checks** (plausibility, cross-source consistency), which are
  returned as a report for the analyst to review.
"""

from __future__ import annotations

from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import COUNTRY_NAMES

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
YEARS = range(2010, 2026)

# Physically possible ranges: values outside them are errors, not outliers.
VALID_RANGES = {
    "salary_eur": (0, 200_000),
    "salary_nac": (0, 100_000_000),  # national currency, e.g. ~8 million HUF
    "hicp": (0, 1_000),
    "price_level": (0, 500),
    "gdp_pc_ppp": (0, 500_000),
    "unemployment": (0, 100),
    "population": (0, 200_000_000),
}


def build_panel(cleaned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer-join the cleaned tables on a complete EU27 x year grid."""
    grid = pd.MultiIndex.from_product(
        [sorted(COUNTRY_NAMES), YEARS], names=["iso3", "year"]
    ).to_frame(index=False)

    panel = reduce(
        lambda left, right: left.merge(right, on=["iso3", "year"], how="left"),
        cleaned.values(),
        grid,
    )
    panel.insert(1, "country", panel["iso3"].map(COUNTRY_NAMES))
    return panel


def coverage_report(panel: pd.DataFrame) -> pd.DataFrame:
    """Share of non-missing values per variable, plus which countries/years are missing."""
    rows = []
    for column in VALID_RANGES:
        missing = panel[panel[column].isna()]
        rows.append(
            {
                "variable": column,
                "coverage": panel[column].notna().mean(),
                "missing_countries": sorted(
                    c for c, g in missing.groupby("iso3") if len(g) == len(YEARS)
                ),
                "missing_years": sorted(
                    y for y, g in missing.groupby("year") if len(g) == panel["iso3"].nunique()
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Run hard checks (raise on failure) and return a table of soft checks."""
    # --- hard checks -------------------------------------------------------
    if panel.duplicated(["iso3", "year"]).any():
        raise ValueError("Duplicate (iso3, year) rows in the panel.")
    for column, (low, high) in VALID_RANGES.items():
        values = panel[column].dropna()
        if not values.between(low, high).all():
            raise ValueError(f"{column} has values outside [{low}, {high}].")

    # --- soft checks -------------------------------------------------------
    checks = []

    # HICP is indexed to 2015 = 100, so every country should be ~100 in 2015.
    hicp_2015 = panel.loc[panel["year"] == 2015, "hicp"]
    checks.append(
        {
            "check": "HICP equals 100 in base year 2015",
            "passed": bool(np.allclose(hicp_2015, 100, atol=0.05)),
            "detail": f"range {hicp_2015.min():.2f}-{hicp_2015.max():.2f}",
        }
    )

    # Price level index is relative to the EU average, so the
    # population-weighted mean across the EU27 should be close to 100.
    weighted = (
        panel.dropna(subset=["price_level"])
        .groupby("year")
        .apply(lambda g: np.average(g["price_level"], weights=g["population"]), include_groups=False)
    )
    checks.append(
        {
            "check": "Population-weighted price level is about 100",
            "passed": bool(weighted.between(95, 105).all()),
            "detail": f"range {weighted.min():.1f}-{weighted.max():.1f}",
        }
    )

    # Cross-source consistency: salaries (Eurostat) and GDP per capita
    # (World Bank) are measured independently but should rank countries
    # similarly. A low rank correlation would suggest a merge error.
    rhos = []
    for _, year in panel.dropna(subset=["salary_eur", "gdp_pc_ppp"]).groupby("year"):
        rho, _ = stats.spearmanr(year["salary_eur"], year["gdp_pc_ppp"])
        rhos.append(rho)
    checks.append(
        {
            "check": "Salary (Eurostat) vs GDP per capita (World Bank) rank correlation > 0.7",
            "passed": bool(min(rhos) > 0.7),
            "detail": f"Spearman rho range {min(rhos):.2f}-{max(rhos):.2f}",
        }
    )

    # Year-over-year jumps in nominal salaries above 25 % are unusual and
    # worth inspecting (could be a real shock or a statistical break).
    growth = panel.sort_values("year").groupby("iso3")["salary_eur"].pct_change()
    jumps = panel.loc[growth.abs() > 0.25, ["iso3", "year"]]
    checks.append(
        {
            "check": "No year-over-year salary change above 25 %",
            "passed": jumps.empty,
            "detail": ", ".join(f"{r.iso3} {r.year}" for r in jumps.itertuples()) or "none",
        }
    )
    return pd.DataFrame(checks)


def save_panel(panel: pd.DataFrame, name: str = "panel.csv") -> Path:
    """Write the panel to data/processed and return the path."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / name
    panel.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    from src import cleaning, eurostat, worldbank

    cleaned = cleaning.clean_all(eurostat.download_all(), worldbank.download_all())
    panel = build_panel(cleaned)
    pd.set_option("display.width", 160, "display.max_colwidth", 80)
    print(coverage_report(panel), "\n")
    print(validate_panel(panel), "\n")
    print("Saved", save_panel(panel))
