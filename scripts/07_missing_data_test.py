"""Remove days from some households and test how hesitation responds (Fig. 6 of the manuscript)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (OUT, FIG, FEATURES, ARCH, SAATY, PROTO, ALPHA, M, REPORTED_SIZES,
                    load_days, daily_features, build_ifs, rel)
from wssifcm_core import wss_ifcm, ahp_weights

LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9]  # share of each affected household's days removed
SHARE, REPS, SEED = 0.30, 20, 42    # share of households affected, repetitions, seed respectively


def complete_days():
    days = load_days()
    daily = daily_features(days)
    return daily[days.valid].sort_index()


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    dv = complete_days()
    hh = sorted(dv.index.get_level_values('Customer').unique())
    days = [dv.loc[h][FEATURES].values for h in hh]
    N = len(hh)
    W = np.diag(ahp_weights(SAATY)[0])

    def fit(mu, pi):
        _, _, Us, _ = wss_ifcm(mu, PROTO, pi, np.ones(N), W, archetype_names=ARCH,
                               c=4, m=M, alpha=ALPHA, exact_ao=True)
        return Us.argmax(1), Us.max(1)

    ARMS = {'kept': True, 'removed': False}
    ref = {a: fit(*build_ifs(days, h))[0] for a, h in ARMS.items()}
    sizes = np.bincount(ref['kept'], minlength=4).tolist()
    print('full-record cluster sizes (hesitation kept):', sizes)
    assert sizes == REPORTED_SIZES, 'full-record partition does not match the reported one'

    rng = np.random.default_rng(SEED)
    rows = []
    for pattern in ['block', 'scattered']:
        for lev in LEVELS:
            for rep in range(REPS):
                gapped = np.zeros(N, bool)
                gapped[rng.choice(N, int(SHARE * N), replace=False)] = True
                arrs = []
                for i, a in enumerate(days):
                    if gapped[i]:
                        k = int(round(lev * len(a)))
                        if pattern == 'block':
                            s = rng.integers(0, len(a) - k + 1)
                            drop = np.arange(s, s + k)
                        else:
                            drop = rng.choice(len(a), k, replace=False)
                        a = np.delete(a, drop, axis=0)
                    arrs.append(a)
                for arm, hes in ARMS.items():
                    mu, pi = build_ifs(arrs, hes)
                    lab, dom = fit(mu, pi)
                    flip = lab != ref[arm]
                    rows.append(dict(pattern=pattern, level=lev, rep=rep, hesitation=arm,
                                     pibar_gap=pi.mean(1)[gapped].mean(), pibar_full=pi.mean(1)[~gapped].mean(),
                                     dom_gap=dom[gapped].mean(), dom_full=dom[~gapped].mean(),
                                     flip_gap=100 * flip[gapped].mean(), flip_full=100 * flip[~gapped].mean()))
            print(f'  {pattern:9s} level {lev:.0%} done')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'missing_data_test.csv', index=False)
    summ = df.groupby(['pattern', 'hesitation', 'level']).mean(numeric_only=True).drop(columns='rep')
    pd.set_option('display.width', 200)
    print(summ.round(3).to_string())

    b = df[df.pattern == 'block']
    pos = np.arange(len(LEVELS))
    COL = {'kept': '#1f77b4', 'removed': '#7f7f7f'}
    NAME = {'kept': 'Hesitation kept', 'removed': 'Hesitation removed'}
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5))
    k = b[b.hesitation == 'kept'].groupby('level')
    axs[0].errorbar(pos, k.pibar_gap.mean(), yerr=k.pibar_gap.std(), color=COL['kept'], marker='o', ms=4,
                    capsize=2, label='Households with gaps')
    axs[0].errorbar(pos, k.pibar_full.mean(), yerr=k.pibar_full.std(), color=COL['kept'], marker='s', ms=4,
                    capsize=2, ls='--', label='Complete households')
    axs[0].set_ylabel('Mean hesitation')
    axs[0].set_title('(a) Hesitation', fontsize=10)
    for arm in ARMS:
        s = b[b.hesitation == arm]
        g = (s.dom_gap - s.dom_full).groupby(s.level)
        axs[1].errorbar(pos + (0.04 if arm == 'kept' else -0.04), g.mean(), yerr=g.std(), color=COL[arm],
                        marker='o', ms=4, capsize=2, label=NAME[arm])
        g = s.groupby('level').flip_gap
        axs[2].errorbar(pos + (0.04 if arm == 'kept' else -0.04), g.mean(), yerr=g.std(), color=COL[arm],
                        marker='o', ms=4, capsize=2, label=NAME[arm])
    axs[1].axhline(0, color='k', lw=0.6)
    axs[1].set_ylabel('Dominance strength,\nwith gaps minus complete')
    axs[1].set_title('(b) Softness of assignment', fontsize=10)
    axs[2].set_ylabel('Households with gaps whose\narchetype changes (%)')
    axs[2].set_title('(c) Archetype changes', fontsize=10)
    for ax in axs:
        ax.set_xticks(pos)
        ax.set_xticklabels([f'{100 * v:g}' for v in LEVELS])
        ax.set_xlabel('Days removed (%)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_missing_data.pdf')
    print('wrote', rel(FIG / 'fig_missing_data.pdf'))


if __name__ == '__main__':
    main()
