"""Plot Figs. 2, 3, 4, 5 and 8 from the files in outputs/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, FIG, FEATURES, SHORT, ARCH, SAATY, PROTO, ALPHA, M, read_ifs, rel
from wssifcm_core import wss_ifcm, ahp_weights

FIG.mkdir(exist_ok=True)

REQUIRED = {
    'household_ifs.csv':   '01_pipeline.py',
    'memberships.csv':     '01_pipeline.py',
    'topsis_ranking.csv':  '01_pipeline.py',
    'validity_sweep.csv':  '01_pipeline.py',
}
_missing = {f: src for f, src in REQUIRED.items() if not (OUT / f).exists()}
if _missing:
    print("Missing inputs in outputs/:")
    for f, src in sorted(_missing.items()):
        print("  %-22s <- run scripts/%s first" % (f, src))
    raise SystemExit(1)

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                     'figure.dpi': 150, 'savefig.bbox': 'tight',
                     'font.family': 'DejaVu Sans'})
FSHORT = SHORT
COL = {'Passive Exporter': '#4878CF', 'Active Self-Optimizer': '#EE854A',
       'Grid-Dependent Prosumer': '#6ACC64', 'Flexible Responder': '#D65F5F'}
P = PROTO

ifs = read_ifs()
X, PIM = ifs['mu'][FEATURES].values, ifs['pi'][FEATURES].values
N = len(X)
w = ahp_weights(SAATY)[0]; W = np.diag(w)
sw = np.ones(N)

V4, _, Us4, hist = wss_ifcm(X, P, PIM, sw, W, archetype_names=ARCH,
                            c=4, m=M, alpha=ALPHA, exact_ao=True)
lab = Us4.argmax(1); dom = np.array(ARCH)[lab]
written = pd.read_csv(OUT / 'memberships.csv',
                      index_col=0)['dominant_archetype'].reindex(ifs.index)
assert (written.values == dom).all(), "labels differ from outputs/memberships.csv"
pib = PIM.mean(1)

top = pd.read_csv(OUT / 'topsis_ranking.csv')
top_i = top.set_index('Customer').loc[ifs.index]
cc = top_i['CC'].values
print("[stats] mean pi_bar =", round(pib.mean(), 4), "| range",
      round(pib.min(), 3), "-", round(pib.max(), 3))
print("[stats] CC overall:", round(cc.min(), 3), "-", round(cc.max(), 3),
      "median", round(np.median(cc), 3))
for a in ARCH:
    m_ = dom == a
    print(f"[stats] mean CC {a:26s} = {cc[m_].mean():.3f}  (n={m_.sum()})")
print("[stats] corr(CC, u*_ASO) =",
      round(np.corrcoef(cc, Us4[:, 1])[0, 1], 3))
_, _, Us0, _ = wss_ifcm(X, P, np.zeros_like(PIM), sw, W, archetype_names=ARCH,
                        c=4, m=M, alpha=ALPHA, exact_ao=True)
unmoved = Us0.argmax(1) == lab
delta = Us4.max(1) - Us0.max(1)
print("[stats] ablation: moved =", int((~unmoved).sum()),
      "| corr(pi_bar, dominance delta | unmoved) =",
      round(np.corrcoef(pib[unmoved], delta[unmoved])[0, 1], 3))
print("[stats] objective: iters =", len(hist), "monotone =",
      bool(np.all(np.diff(hist) <= 1e-9)))

sw_df = pd.read_csv(OUT / 'validity_sweep.csv')
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
panels = [(axes[0], '(a) PC and PE', [('PC', '#4878CF'), ('PE', '#D65F5F')]),
          (axes[1], '(b) MPC and PEB', [('MPC', '#4878CF'), ('PEB', '#D65F5F')]),
          (axes[2], '(c) XB', [('XB', '#6ACC65')])]
for ax, title, series in panels:
    for col, colour in series:
        ax.plot(sw_df['c'], sw_df[col], 'o-', color=colour, ms=4, label=col)
    ax.axvline(3, color='grey', ls=':', lw=1)
    ax.set_xlabel('number of clusters $c$')
    ax.set_title(title, fontsize=8.5)
    ax.set_xticks(sw_df['c'])
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend(fontsize=7, frameon=False)
fig.savefig(FIG / 'fig_validity_sweep.pdf')
plt.close(fig)

ang = np.linspace(0, 2 * np.pi, 7, endpoint=False).tolist()
ang += ang[:1]
fig, ax = plt.subplots(figsize=(4.6, 4.2), subplot_kw=dict(polar=True))
for k, a in enumerate(ARCH):
    vals = V4[k].tolist() + [V4[k][0]]
    ax.plot(ang, vals, color=COL[a], lw=1.6, label=a)
    ax.fill(ang, vals, color=COL[a], alpha=0.08)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(FSHORT, fontsize=9)
ax.set_ylim(0, 0.85); ax.set_yticks([0.2, 0.4, 0.6, 0.8])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8'], fontsize=7)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=8,
          frameon=False)
fig.savefig(FIG / 'fig_archetype_radar.pdf')
plt.close(fig)

P3 = np.vstack([P[[0, 2]].mean(0), P[1], P[3]])
ARCH3 = ['Passive/Grid-Reliant', 'Active Self-Optimizer', 'Flexible Responder']
_, _, Us3, _ = wss_ifcm(X, P3, PIM, sw, W, archetype_names=ARCH3,
                        c=3, m=M, alpha=ALPHA, exact_ao=True)
d3 = np.array(ARCH3)[Us3.argmax(1)]
ct = pd.crosstab(pd.Series(dom), pd.Series(d3)).reindex(index=ARCH, columns=ARCH3,
                                                        fill_value=0)
print("[stats] c3 crosstab check:\n", ct.to_string())
fig, ax = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
im = ax.imshow(ct.values, cmap='Blues', vmin=0, vmax=ct.values.max())
for i in range(4):
    for j in range(3):
        v = ct.values[i, j]
        ax.text(j, i, str(v), ha='center', va='center', fontsize=10,
                color='white' if v > 45 else '#1f3b57',
                fontweight='bold' if v > 0 else 'normal')
ax.set_xticks(range(3), ['Passive/\nGrid-Reliant', 'Active\nSelf-Optimizer',
                         'Flexible\nResponder'], fontsize=8)
ax.set_yticks(range(4), ARCH, fontsize=8)
ax.set_xlabel(r'three-cluster solution ($c=3$)')
ax.set_ylabel(r'four-archetype solution ($c=4$)')
ax.add_patch(plt.Rectangle((-0.5, 1.5), 3, 1, fill=False, edgecolor='#D65F5F',
                           lw=1.8))
fig.savefig(FIG / 'fig_c3_crosstab.pdf')
plt.close(fig)

lofo = {}
for d_ in range(7):
    ix = [k for k in range(7) if k != d_]
    w6 = ahp_weights(SAATY[np.ix_(ix, ix)])[0]
    _, _, Ud, _ = wss_ifcm(X[:, ix], P[:, ix], PIM[:, ix], sw, np.diag(w6),
                           archetype_names=ARCH, c=4, m=M, alpha=ALPHA,
                           exact_ao=True)
    lofo[FSHORT[d_]] = adjusted_rand_score(lab, Ud.argmax(1))
print("[stats] LOFO:", {k: round(v, 3) for k, v in lofo.items()})
srt = sorted(lofo.items(), key=lambda kv: kv[1])
fig, ax = plt.subplots(figsize=(4.8, 2.8), constrained_layout=True)
names = [k for k, _ in srt]; vals = [v for _, v in srt]
cols = ['#D65F5F' if v < 0.55 else ('#EE854A' if v < 0.8 else '#4878CF')
        for v in vals]
ax.barh(names, vals, color=cols, height=0.62)
for i, v in enumerate(vals):
    ax.text(v + 0.012, i, f"{v:.2f}", va='center', fontsize=8)
ax.axvline(1.0, color='grey', ls=':', lw=1)
ax.set_xlabel('ARI vs. full seven-feature partition after dropping the feature')
ax.set_xlim(0, 1.06)
ax.text(1.0, len(vals) - 0.3, 'full\npartition', fontsize=7, color='grey',
        ha='center')
fig.savefig(FIG / 'fig_lofo.pdf')
plt.close(fig)

rank = top_i['rank'].values
fig, ax = plt.subplots(figsize=(6.6, 2.9), constrained_layout=True)
for a in ARCH:
    m_ = dom == a
    ax.scatter(rank[m_], cc[m_], s=13, color=COL[a], label=f"{a} ({m_.sum()})",
               alpha=0.85, linewidths=0)
ax.set_xlabel('TOPSIS rank (1 = closest to the engaged ideal)')
ax.set_ylabel('closeness coefficient CC')
ax.legend(fontsize=7.5, ncol=2, frameon=False, loc='upper right')
ax.grid(alpha=0.3)
fig.savefig(FIG / 'fig_topsis.pdf')
plt.close(fig)

print("[done] figures written to", rel(FIG) + "/")
