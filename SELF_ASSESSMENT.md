# Self-assessment

**Project:** Are EU Wages Converging? Inflation, real wages and the cost of living in the EU, 2010–2025
**Deliverables:** `notebooks/analysis.ipynb` (main report), the `src/` package, the unit tests in `tests/`, and this repository

The scores follow the grading criteria in the project guidelines. Each score points to the parts of the project that support it, and the main weaknesses are listed for each criterion.

## Minimum criteria

| Criterion | Status |
|---|---|
| Legal requirements | Only public, openly licensed statistics (Eurostat, World Bank) are used. No personal data. The code only reads public APIs and writes inside the project folder. |
| Functional code | The notebook runs from top to bottom without errors (`jupyter nbconvert --execute`), and all 52 unit tests pass (`pytest`). |
| Deliverables on time | Jupyter notebook in English, with math and Python code. Public GitHub repository with more than 10 meaningful commits, spread over the project week. |
| Project guidelines | Two independent data sources, merged and validated. This self-assessment is included. |
| Academic integrity | All literature, data and software are cited in the notebook (Section 9). Methods are cited where they are used. See also *Use of AI tools* below. |

## Scores

| Criterion | Max | Self-assessed |
|---|---:|---:|
| Problem understanding, formulation and significance | 15 | 14 |
| Writing layout | 20 | 18 |
| Mathematical understanding and research | 15 | 14 |
| Code quality | 15 | 14 |
| Methods; data handling, analysis and processing | 20 | 18 |
| Communication | 15 | 14 |
| **Total** | **100** | **92** |

### Problem understanding, formulation and significance: 14 / 15

* The research question is stated explicitly (Section 1.1) and translated into mathematical form: σ-convergence as the cross-country standard deviation of log wages, and β-convergence as the slope of a growth regression (Section 1.3).
* Significance: EU cohesion policy, Bulgaria's euro adoption in 2026, and labour migration (Section 1.2).
* Three testable hypotheses H1–H3, each with its test specified in advance (Section 1.4). Related work covers Solow, Barro & Sala-i-Martin, Baumol and its critics, Quah's Galton's-fallacy argument, and Mankiw–Romer–Weil, with the pros and cons of each approach (Section 1.5).
* Scope, assumptions and constraints are stated explicitly: country coverage, the Netherlands gap, gross average wages, N = 26, and the analysis being descriptive rather than causal (Section 1.6).
* *Weakness:* the question is descriptive. The project cannot say *why* wages converged, which is acknowledged in Sections 1.6 and 8.4.

### Writing layout: 18 / 20

* Nine numbered sections, with a contents list, numbered subsections, and 14 numbered and titled figures.
* Each analytical section follows the same pattern: motivation, then math, then code, then interpretation, then a highlighted result paragraph.
* The text interprets every table and figure, including results that contradict a first impression. Examples: the apparent post-2019 slowdown that turns out to be caused by statistical breaks (Section 5.4), and Galton's fallacy (Section 6).
* *Weakness:* the notebook is long (about 95 cells), and some tables are wide. A reader looking only for the results has to rely on the result paragraphs and Section 8.

### Mathematical understanding and research: 14 / 15

* **Index numbers (Section 3):** rebasing, the bias of the arithmetic mean against the geometric mean (via the AM–GM inequality), log growth, the Fisher relation and the error of its linear approximation.
* **Dispersion (Section 5):** four measures compared, with a proof of scale invariance, the approximation σ ≈ CV, and the O(n log n) formula for the Gini coefficient. A paired bootstrap, with a discussion of what it means when the sample *is* the population.
* **Regression (Sections 6–7):**
  * OLS derived from the normal equations, with a convexity argument;
  * classical and HC1 covariances;
  * one-sided tests;
  * a derivation of β = −(1 − e^(−λT))/T from a convergence model, with the half-life and a confidence interval obtained by transforming the endpoints of β's interval;
  * leverage and Cook's distance, Breusch–Pagan and Shapiro–Wilk;
  * F-tests for nested models, variance inflation factors, and the Frisch–Waugh–Lovell theorem with a proof sketch.
* **Clustering (Section 7.2):** the k-means objective, a proof that Lloyd's algorithm never increases the objective, k-means++, the silhouette, and an exact within/between variance decomposition with a proof.
* Similar concepts are compared: σ against β convergence, absolute against conditional convergence, classical against robust standard errors, and exchange rates against PPS.
* 22 literature references, 2 data sources and 5 software references. Each method is cited where it is used.
* *Weakness:* the proofs are sketches rather than fully formal proofs, and the asymptotic theory behind the bootstrap and the Breusch–Pagan test is only cited, not derived.

### Code quality: 14 / 15

* Separation of concerns: data access (`eurostat.py`, `worldbank.py`), cleaning, merging and validation, indicators, convergence measures, regression, clustering and plotting each live in their own module. `src/pipeline.py` rebuilds the dataset with one command.
* Every public function has a docstring and type hints. The module docstrings state the mathematics the code implements.
* OLS, the bootstrap, k-means and the silhouette are written from scratch with NumPy, and then verified against NumPy `lstsq`, SciPy and scikit-learn. There are 52 unit tests in total, including offline tests of the API clients (JSON-stat parsing, pagination, error responses). Other tests check mathematical identities: Cook's distance against leave-one-out refits, the F-statistic against t², VIF against the inverse correlation matrix, and FWL.
* Efficiency: the code is vectorised, linear systems are solved rather than matrices inverted, the Gini uses the O(n log n) sorted formula, and API downloads are cached with retries.
* *Weakness:* the plotting module is small, and some figure code still lives in the notebook. The retry logic of the API clients is not tested.

### Methods; data handling, analysis and processing: 18 / 20

* **Two independent sources:** Eurostat (wages, HICP, price levels) and the World Bank (GDP per capita in PPP, unemployment, population).
* **Merging:** the two sources use different country codes (ISO2 with Eurostat's EL for Greece, against ISO3), which are harmonised before an outer join on a full country × year grid.
* **Validation:** coverage reports, plus hard and soft checks: valid value ranges, the HICP base year, the population-weighted price level, a rank correlation between the sources, and large year-on-year jumps.
* **Data problems found and handled:**
  * the Netherlands is missing from the salary data;
  * 2025 price levels are not yet published;
  * Romania (2018) and Lithuania (2019) have tax-reform breaks, which were detected, explained, corrected and used as a robustness check;
  * deflating EUR salaries by HICP is wrong, as the Hungary example shows.
* **Methods:**
  * EDA with 5 figures;
  * σ-convergence with 4 measures and a bootstrap;
  * β-convergence with diagnostics and 8 robustness specifications;
  * a non-linearity test;
  * conditional convergence with controls;
  * k-means clustering;
  * a club-convergence test with an interaction term.
* Assumptions are checked rather than assumed. Where they fail, the result is reported: for example, the residuals' U-shape leads to the quadratic term, which leads to club convergence.
* *Weakness:* N = 26 limits statistical power and the number of controls, and the break correction is approximate. A panel-data approach using every year would make fuller use of the data (Section 8.5).

### Communication: 14 / 15

* Section 8 answers the research question directly, gives a table of hypotheses and results, illustrates the convergence speed for Bulgaria with an uncertainty range, and lists 7 limitations and 5 possible extensions.
* Negative and mixed results are reported as clearly as positive ones: no convergence among the old member states, Greece's decline, controls that are not significant, and the optimistic bias of the baseline estimate.
* The repository README explains the question, the results, the data, the project layout and how to reproduce everything.
* *Weakness:* there is no interactive deliverable. All figures are static.

## Use of AI tools

*To be completed by the author before submission.* The course requires that sources be documented and credited. This project was developed with the help of an AI assistant (Claude, by Anthropic), which also appears as a co-author in the commit history. Describe here which parts it helped with and how you checked and understood the results.
