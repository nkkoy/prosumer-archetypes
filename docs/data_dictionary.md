# Output files

All files in `outputs/` are written by the numbered scripts. `Customer` is the
anonymous household number (1 to 300) used in the Ausgrid data.

## Features

The seven features are computed per household and day (Eqs. 1-2 of the manuscript)
and summarised per household by their median over complete days.

| Column | Short | Meaning |
|---|---|---|
| `PV_Yield` | PVY | daily generation divided by installed capacity (kWh/kWp) |
| `Self_Sufficiency` | SSR | coincident energy as a share of consumption |
| `Coincidence` | CCR | coincident energy as a share of generation |
| `Daytime_Shift` | DLS | share of consumption between 09:00 and 15:00 |
| `Load_Factor` | LDF | mean half-hourly consumption divided by the daily peak |
| `Peak_Avoidance` | PKA | share of consumption outside 17:00 to 21:00 |
| `Controlled_Load` | CLS | controlled-load energy as a share of all load |

Coincident energy is the sum over the day of the half-hourly minimum of
consumption and generation. The households are gross-metered, so this measures
timing overlap, not behind-the-meter self-consumption.

## Files

| File | Written by | Contents |
|---|---|---|
| `raw_features.csv` | 01 | Household medians of the seven daily features, before scaling |
| `household_ifs.csv` | 01 | Membership `mu`, hesitation `pi` and non-membership `nu` for each household and feature (two header rows, the first naming the degree and the second the feature); `mu + pi + nu = 1` |
| `memberships.csv` | 01 | Membership of each household in the four archetypes, its dominant archetype and its dominance strength (largest membership) |
| `archetype_centroids.csv` | 01 | Learned archetype centroids in membership units (Fig. 3) |
| `topsis_ranking.csv` | 01 | Closeness coefficient `CC`, distances to the positive (`d_plus`) and negative (`d_minus`) ideals, dominant archetype and rank, sorted by rank |
| `validity_sweep.csv` | 01 | PC, PE, XB, MPC and PEB for 2 to 6 clusters (Fig. 2) |
| `memberships_c3.csv` | 01 | Memberships and dominant cluster of the three-cluster granularity check |
| `summary.json` | 01 | Selected anchoring strength, archetype sizes, AHP weights and consistency ratio, and the robustness results of the pipeline |
| `capacity_per_customer.csv` | 02 | Installed PV capacity (kWp) of each household, read from the raw files |
| `capacity_crosstab.csv` | 02 | Number of households per archetype and capacity quartile |
| `baselines_comparison.csv` | 03 | Agreement (ARI) with wssIFCM, subsample stability, mean dominance, % graded and silhouette for each method (Table 6) |
| `missing_data_test.csv` | 07 | One row per removal pattern, level, repetition and model (hesitation kept or removed): mean hesitation, mean dominance and % of changed archetypes for households with gaps (`_gap`) and complete households (`_full`) |

## Figures

| File | Manuscript | Written by |
|---|---|---|
| `fig_hesitation_dist.pdf` | Fig. 1 | 04 |
| `fig_validity_sweep.pdf` | Fig. 2 | 05 |
| `fig_archetype_radar.pdf` | Fig. 3 | 05 |
| `fig_lofo.pdf` | Fig. 4 | 05 |
| `fig_c3_crosstab.pdf` | Fig. 5 | 05 |
| `fig_missing_data.pdf` | Fig. 6 | 07 |
| `fig_baselines_scatter.pdf` | Fig. 7 | 06 |
| `fig_topsis.pdf` | Fig. 8 | 05 |
