"""Refit the archetypes without the days flagged by the anomaly rules of Ratnam et al. (2017)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEATURES, SHORT, ARCH, SAATY, PROTO, ALPHA, M, REPORTED_SIZES,
                    load_days, daily_features, build_ifs)
from wssifcm_core import wss_ifcm, ahp_weights

days = load_days()
index, gc, gg, valid = days.index, days.gc, days.gg, days.valid

# Ratnam et al. give the thresholds in kW; the data are kWh per half-hour, so each is halved.
gcz, ggz = np.nan_to_num(gc), np.nan_to_num(gg)
fL = (gcz < 0.003).all(axis=1)
fG1 = (ggz < 0.03).all(axis=1)
fG2 = (ggz < 0.0505).all(axis=1) & (ggz.sum(axis=1) <= 0.325)
fG3 = ggz[:, :10].sum(axis=1) > 0.02
flags = pd.DataFrame({'L': fL, 'G1': fG1, 'G2': fG2, 'G3': fG3}, index=index)[valid]
flags['any'] = flags.any(axis=1)
flags['gen'] = flags[['G1', 'G2', 'G3']].any(axis=1)
per = flags.groupby(level='Customer').sum()

print('Customers with >= 1 flagged day (Ratnam et al. counts in brackets):')
print(f"  load L      : {(per.L > 0).sum():3d}  [7]")
print(f"  gen G1      : {(per.G1 > 0).sum():3d}  [209]")
print(f"  gen G2      : {(per.G2 > 0).sum():3d}  [191, of which 36 not in G1]  "
      f"-> not in G1 here: {((per.G2 > 0) & (per.G1 == 0)).sum()}")
print(f"  gen G3      : {(per.G3 > 0).sum():3d}  [6, of which 1 new]")
print(f"  gen any     : {(per.gen > 0).sum():3d}  [246]")
print(f"  load and gen: {((per.L > 0) & (per.gen > 0)).sum():3d}  [7]")
print(f"  clean (none): {(per['any'] == 0).sum():3d}  [54]")
print(f"Flagged days: {int(flags['any'].sum()):,} of {len(flags):,} complete days "
      f"({100 * flags['any'].mean():.2f}%)")
share = per['any'] / flags.groupby(level='Customer').size()
print(f"Flagged share per household: median {100 * share.median():.2f}%, "
      f"90th pct {100 * share.quantile(.9):.2f}%, max {100 * share.max():.1f}% "
      f"(customer {share.idxmax()})")
print('Households with the most flagged days:')
print((100 * share.sort_values(ascending=False).head(8)).round(1).to_string())

dv = daily_features(days)[valid].sort_index()
fl = flags.loc[dv.index]
hh = sorted(dv.index.get_level_values('Customer').unique())
W = np.diag(ahp_weights(SAATY)[0])
N = len(hh)


def fit(day_arrays):
    mu, pi = build_ifs(day_arrays, True)
    _, _, Us, _ = wss_ifcm(mu, PROTO, pi, np.ones(N), W, archetype_names=ARCH,
                           c=4, m=M, alpha=ALPHA, exact_ao=True)
    return Us.argmax(1), Us.max(1), pi.mean(1), mu


def report(name, lab, dom):
    moved = lab != ref
    print(f"\n[{name}] sizes {np.bincount(lab, minlength=4).tolist()}, "
          f"ARI vs reported {adjusted_rand_score(ref, lab):.3f}, "
          f"{moved.sum()} of {N} change archetype")
    if moved.any():
        tab = pd.crosstab(pd.Series(np.array(ARCH)[ref], name='reported'),
                          pd.Series(np.array(ARCH)[lab], name='after'))
        print(tab.to_string())
        print(f"  dominance of movers (reported fit): median {np.median(dom0[moved]):.3f} "
              f"vs non-movers {np.median(dom0[~moved]):.3f}")
    return moved


ref, dom0, pib0, mu0 = fit([dv.loc[h][FEATURES].values for h in hh])
print(f"\nReported partition sizes {np.bincount(ref, minlength=4).tolist()}")
assert np.bincount(ref, minlength=4).tolist() == REPORTED_SIZES

sh = np.array([share.get(h, 0.0) for h in hh])
rho, p = spearmanr(sh, pib0)
print(f"Hesitation vs flagged-day share (reported fit): Spearman rho {rho:.3f} (p {p:.3g})")
top = sh >= np.quantile(sh, 0.9)
print(f"  mean hesitation: top 10% flagged {pib0[top].mean():.3f} vs others {pib0[~top].mean():.3f}")

rows = {}
for name, col in [('drop all flagged days', 'any'), ('drop load-flagged days only', 'L'),
                  ('drop generation-flagged days only', 'gen')]:
    arrs = []
    for h in hh:
        a, f_ = dv.loc[h][FEATURES].values, fl.loc[h][col].values
        arrs.append(a[~f_])
    lab, dom, pib, mu = fit(arrs)
    rows[name] = report(name, lab, dom)
    if col == 'any':
        moved = rows[name]
        print(f"  flagged share of movers: median {100 * np.median(sh[moved]):.2f}% "
              f"vs non-movers {100 * np.median(sh[~moved]):.2f}%" if moved.any() else '')
        print(f"  feature medians shift (mean |change| in membership units): "
              + ', '.join(f"{s}={d:.3f}" for s, d in zip(SHORT, np.abs(mu - mu0).mean(0))))

clean = sh == 0
print(f"\nRatnam 'clean' households (no flagged day): {clean.sum()}; "
      f"reported archetype mix {np.bincount(ref[clean], minlength=4).tolist()} "
      f"vs all {np.bincount(ref, minlength=4).tolist()}")
