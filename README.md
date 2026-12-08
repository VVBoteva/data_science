# Are EU Wages Converging?

**Inflation, real wages and the cost of living across the EU, 2010–2025**

## Research question

Since 2010, have wages in lower-income EU countries (such as Bulgaria) been
catching up with those in higher-income countries once inflation is taken
into account? Is the gap between member states narrowing?

The project tests the economic **convergence hypothesis** in two forms:

- **σ-convergence**: the dispersion of (log) real wages across countries decreases over time.
- **β-convergence**: countries with lower initial wages grow faster, i.e. the slope
  β in `growth = α + β · log(initial wage) + ε` is negative.

## Data sources

| Source | Indicators |
|---|---|
| [Eurostat](https://ec.europa.eu/eurostat) | HICP inflation, earnings / labour costs, price level indices |
| [World Bank](https://data.worldbank.org) | GDP per capita (PPP), unemployment rate, population |

## Repository structure

```
├── data/
│   ├── raw/          # downloaded data (not committed, re-created by src/ scripts)
│   └── processed/    # cleaned and merged datasets
├── notebooks/        # main analysis notebook
├── src/              # reusable code: data fetching, cleaning, models
└── tests/            # unit tests
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Status

Work in progress — final exam project, Data Science course (December 2026).
