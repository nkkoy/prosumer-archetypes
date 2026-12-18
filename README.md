# Uncertainty-aware prosumer archetypes from smart-meter data

Code for the following manuscript, which has not yet been published.

> N. K. K. Ofori-Yeboah and P. Musilek, "Uncertainty-aware prosumer archetypes from smart-meter data: exact intuitionistic fuzzy clustering with context-derived hesitation," manuscript prepared for *Energy Informatics*.

The code groups 300 gross-metered Australian solar households (Ausgrid, July 2010 to June 2013) into four graded archetypes. Each household's hesitation is measured from the day-to-day variability and the completeness of its own meter record. The hesitation sets the household's fuzzifier in a weighted, semi-supervised intuitionistic fuzzy c-means (wssIFCM), so households with uncertain records get softer assignments and carry less weight when the archetypes are estimated.

A single command reproduces all results and figures in the manuscript from the raw data, then checks the numbers against those reported in the manuscript.

## Repository layout

```
prosumer-archetypes/
├─ README.md
├─ LICENSE                  MIT licence for the code
├─ DATA_LICENSE.md          licence and attribution for the data
├─ CITATION.cff             how to cite this code
├─ requirements.txt         pip dependencies (versions used for the manuscript)
├─ environment.yml          conda environment with the same versions
├─ run_all.py               runs the ten numbered scripts in order
├─ scripts/
│  ├─ common.py             shared settings, data loading, Saaty matrix, prototypes
│  ├─ wssifcm_core.py       solver, validity indices, AHP, TOPSIS
│  ├─ 01_pipeline.py … 10_formulation_checks.py
│  └─ reported_values.json  values reported in the manuscript, used by script 09
├─ data/raw/README.md       where to get the Ausgrid files
└─ docs/data_dictionary.md  what each output file contains
```

Running the code creates `outputs/` (result tables), `figures/` (the manuscript figures as PDF) and `logs/`.

## Setup

The results in the manuscript were produced with Python 3.13 and the package versions in `requirements.txt`.

With pip:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

With conda:

```
conda env create -f environment.yml
conda activate prosumer-archetypes
```

## Data

The Ausgrid Solar Home Electricity dataset was released by Ausgrid under a Creative Commons Attribution 3.0 Australia licence. The raw files are not included here. `data/raw/README.md` explains where to download them, which files are needed and how to check that they are the same files used for the manuscript.

## Running

From the repository root:

```
python run_all.py
```

If the data are not in `data/raw/`, point to them as follows:

```
python run_all.py --data-dir path/to/Ausgrid_solar_home_data
```

The run writes the result tables to `outputs/`, the figures to `figures/` and the console output of each step to `logs/`. `python run_all.py --list` shows the plan without running anything. Each script can also be run on its own, for example `python scripts/05_figures.py`, once the steps before it have run.

| Script | What it does |
|---|---|
| `01_pipeline.py` | Reads the raw files, builds the seven daily features and the membership, hesitation and non-membership degrees, computes the AHP weights, selects the anchoring strength, fits wssIFCM, runs the robustness checks that refit the model, ranks the households with TOPSIS and runs the three-cluster check |
| `02_capacity_check.py` | External check against installed PV capacity quartiles |
| `03_baselines.py` | Comparison with eight other clustering methods |
| `04_fig_hesitation.py` | Fig. 1 |
| `05_figures.py` | Figs. 2, 3, 4, 5 and 8 |
| `06_fig_baselines_scatter.py` | Fig. 7 |
| `07_missing_data_test.py` | Missing-data test and Fig. 6 |
| `08_faulty_days_check.py` | Faulty-day test with the anomaly rules of Ratnam et al. (2017) |
| `09_verify_results.py` | Recomputes the reported numbers and compares them with the manuscript |
| `10_formulation_checks.py` | Checks on the estimator, such as the softening identity and that the objective never increases |

Every random step is seeded, so repeated runs give identical results. Script 09 prints `RESULT: 213 passed, 0 failed` when everything matches. With other package versions the last digits of some values may differ, and the check tolerances allow for small differences.

## Where each part of the manuscript comes from

| Manuscript | Source |
|---|---|
| Table 1, Saaty matrix | `SAATY` in `scripts/common.py` |
| Table 2, AHP weights | `01_pipeline.py`, stored in `outputs/summary.json` |
| Table 3, prototypes | `PROTO` in `scripts/common.py` |
| Table 4, robustness checks | `01_pipeline.py` (hesitation ablation, leave-one-out, weight sensitivity, three clusters, leave-one-feature-out), `02_capacity_check.py` (external), `07_missing_data_test.py` (missing data), `08_faulty_days_check.py` (faulty days), `09_verify_results.py` (estimator concordance) |
| Table 5, archetypes at a glance | `outputs/memberships.csv`, `outputs/topsis_ranking.csv`, `outputs/raw_features.csv` |
| Table 6, other methods | `03_baselines.py`, `outputs/baselines_comparison.csv` |
| Figs. 1 to 8 | `figures/` (see the table above) |

The anchoring strength is selected by the two-stage rule of Section 3.6. The selected value, 0.3, is written to `outputs/summary.json`, and the later scripts use it as `ALPHA` in `scripts/common.py`.

## Licence

The code is released under the MIT licence (`LICENSE`). The data licence and the attribution to Ausgrid are described in `DATA_LICENSE.md`.

## Citation

If you use this code, please cite this repository. `CITATION.cff` holds the details, and GitHub shows them under "Cite this repository". The manuscript will be added as the preferred citation once it is published.
