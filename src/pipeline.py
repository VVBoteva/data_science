"""Rebuild the analysis dataset from the two data sources in one step.

Usage (from the project root):

    python -m src.pipeline            # use cached downloads in data/raw/ if present
    python -m src.pipeline --refresh  # download everything again

Steps: download (Eurostat, World Bank) -> clean and harmonise country codes
-> merge into a country-year panel -> validate -> save
``data/processed/panel.csv``. The notebook runs the same steps and explains them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src import cleaning, eurostat, merge, worldbank


def build(refresh: bool = False) -> Path:
    """Run the whole data pipeline and return the path of the saved panel."""
    cleaned = cleaning.clean_all(eurostat.download_all(refresh=refresh), worldbank.download_all(refresh=refresh))
    panel = merge.build_panel(cleaned)
    checks = merge.validate_panel(panel)   # raises on hard failures
    print(checks.to_string(index=False))
    return merge.save_panel(panel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="download the raw data again")
    path = build(refresh=parser.parse_args().refresh)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
