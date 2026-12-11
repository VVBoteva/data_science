# Are EU Wages Converging?

**Inflation, real wages and the cost of living in the European Union, 2010–2025**

Final exam project, Data Science course (December 2026). The full analysis, with math, code and discussion, is in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Research question

> Since 2010, have wages in lower-income EU countries grown faster than wages in higher-income EU countries,
> once inflation and differences in the cost of living are taken into account? And is the gap between member
> states narrowing?

The project tests three hypotheses from the economic convergence literature:

| | Hypothesis | Test |
|---|---|---|
| H1 | **σ-convergence:** the cross-country dispersion of log real wages falls | σ in 2010 vs 2024, paired bootstrap |
| H2 | **β-convergence:** poorer countries grow faster, β < 0 in `g = α + β·ln(w₂₀₁₀) + ε` | one-sided t-test, diagnostics, 8 robustness checks |
| H3 | **conditional convergence:** β stays negative with controls | multiple regression, F-test |

## Main findings

* **Real wages grew fastest where they were lowest:** +141 % in Bulgaria from 2010 to 2025, against −27 % in Greece.
* **H1 supported:** the dispersion of purchasing-power wages across 26 countries fell by a third (σ from 0.36 to 0.24). Bulgaria rose from 41 % to 75 % of the EU average.
* **H2 supported:** β = −0.035 (p < 10⁻⁵). After correcting the Romanian and Lithuanian tax-reform breaks, wage gaps close at about **4 % per year, a half-life of about 17 years**.
* **H3 supported:** controlling for unemployment and the wage/GDP ratio leaves β unchanged.
* **Club convergence:** the catch-up comes entirely from the 13 countries that joined the EU in 2004 or later. Among the older member states there is no convergence, and Greece has fallen far behind. k-means clustering recovers this split without being told about accession dates.

## Data sources

| Source | Datasets / indicators | Used for |
|---|---|---|
| [Eurostat](https://ec.europa.eu/eurostat) (JSON-stat API) | `nama_10_fte` (average full-time salary, EUR and national currency), `prc_hicp_aind` (HICP), `prc_ppp_ind` (price level index) | wages, inflation, purchasing power |
| [World Bank](https://data.worldbank.org) (API v2) | `NY.GDP.PCAP.PP.KD`, `SL.UEM.TOTL.ZS`, `SP.POP.TOTL` | GDP per capita (PPP), unemployment, population |

The two sources use different country codes (Eurostat ISO2 with `EL` for Greece, the World Bank ISO3). They are harmonised, merged into a 27 × 16 country-year panel and validated (`src/merge.py`). The Netherlands has no salary series and is excluded from the wage analysis, and 2025 price levels are not yet published.

## Methods

Index numbers and real wages · four dispersion measures · bootstrap · OLS from the normal equations with classical and HC1 standard errors · one-sided tests · Breusch–Pagan, Shapiro–Wilk, leverage, Cook's distance · convergence speed and half-life · F-test, VIF, Frisch–Waugh–Lovell · k-means (Lloyd + k-means++) and silhouette · within/between variance decomposition.

OLS, the bootstrap, k-means and the silhouette are implemented from scratch and tested against NumPy, SciPy and scikit-learn.

## Repository structure

```
├── notebooks/
│   └── analysis.ipynb      # the report: 9 sections, 14 figures
├── src/
│   ├── eurostat.py         # Eurostat API client (JSON-stat parser, caching)
│   ├── worldbank.py        # World Bank API client (pagination, retries)
│   ├── cleaning.py         # country-code harmonisation, break correction
│   ├── merge.py            # panel construction, coverage report, validation
│   ├── pipeline.py         # one-step rebuild of data/processed/panel.csv
│   ├── indicators.py       # growth rates, real and PPS wages
│   ├── convergence.py      # σ- and β-convergence, bootstrap, half-life
│   ├── regression.py       # OLS, robust SEs, diagnostics, F-test, VIF
│   ├── clustering.py       # k-means and silhouette
│   └── plotting.py         # shared chart style and helpers
├── tests/                  # 52 unit tests (pytest)
├── data/
│   ├── raw/                # API downloads (not committed; re-created automatically)
│   └── processed/panel.csv # the merged, validated panel
├── SELF_ASSESSMENT.md      # self-assessment against the grading criteria
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.pipeline              # download, clean, merge and validate the data (add --refresh to re-download)
pytest                              # run the unit tests
jupyter notebook notebooks/analysis.ipynb
```

The notebook downloads the data itself on the first run (about a minute) and then uses the cache in `data/raw/`. To re-execute it end to end:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

## License and data use

Code: for educational use. The data are published by Eurostat and the World Bank under open licences that allow reuse with attribution. Sources are cited in Section 9 of the notebook.
