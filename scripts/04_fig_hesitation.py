"""Plot household mean hesitation by archetype (Fig. 1 of the manuscript)."""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIG, FEATURES, ARCH, ASHORT, SAATY, PROTO, ALPHA, M, PI_MAX,
                    REPORTED_SIZES, read_ifs, rel)
from wssifcm_core import wss_ifcm, ahp_weights

FIG.mkdir(exist_ok=True)
COLORS = ['#4878CF', '#EE854A', '#6ACC64', '#D65F5F'] #or any prefer choice

ifs = read_ifs()
X = ifs['mu'][FEATURES].values
PI = ifs['pi'][FEATURES].values
w = ahp_weights(SAATY)[0]

V, U, Us, hist = wss_ifcm(X, PROTO, PI, np.ones(len(X)), np.diag(w),
                          archetype_names=ARCH, c=4, m=M, alpha=ALPHA,
                          exact_ao=True)
lab = Us.argmax(1)
sizes = [int((lab == k).sum()) for k in range(4)]
assert sizes == REPORTED_SIZES, f"partition differs from the reported one: {sizes}"
print(f"reported partition confirmed {sizes}; {len(hist)} iterations")

pibar = PI.mean(1)
print(f"pi_bar mean {pibar.mean():.3f}  range {pibar.min():.3f}-{pibar.max():.3f}")
for k, a in enumerate(ASHORT):
    print(f"  median pi_bar[{a}] = {np.median(pibar[lab == k]):.3f}")

rng = np.random.RandomState(0)
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for k in range(4):
    v = pibar[lab == k]
    y = 3 - k
    ax.scatter(v, y + rng.uniform(-0.16, 0.16, len(v)),
               s=9, color=COLORS[k], alpha=0.65, linewidths=0)
    ax.plot([np.median(v)] * 2, [y - 0.26, y + 0.26], color='k', lw=1.4)

ax.axvline(PI_MAX, color='#888', lw=0.9, ls='--')
ax.text(PI_MAX, 3.62, r'design bound $\pi_{\max}$',
        fontsize=7.6, ha='center', color='#555')
ax.set_yticks([3, 2, 1, 0])
ax.set_yticklabels([f"{ARCH[k]} (n={sizes[k]})" for k in range(4)], fontsize=9)
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 0.28)
ax.set_xlabel(r'household mean hesitation $\bar{\pi}_i$', fontsize=9.5)
for s in ['left', 'top', 'right']:
    ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(FIG / 'fig_hesitation_dist.pdf')
print("wrote", rel(FIG / 'fig_hesitation_dist.pdf'))
