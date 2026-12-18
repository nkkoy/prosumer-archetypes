"""Check the estimator: softening identity, monotone objective and starting points."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, FEATURES, ARCH, SAATY, PROTO, ALPHA, M, REPORTED_SIZES, read_ifs
from wssifcm_core import wss_ifcm, ahp_weights, wss_ifcm_multistart

EPS = 1e-10
P = PROTO

ifs = read_ifs()
X, PIM, NU = (ifs[k][FEATURES].values for k in ('mu', 'pi', 'nu'))
N = len(X)
w = ahp_weights(SAATY)[0]; W = np.diag(w)
sw = np.ones(N)
reported = pd.read_csv(OUT / 'memberships.csv', index_col=0)[ARCH].values
problems = []

_, _, Us_leg, h_leg = wss_ifcm(X, P, PIM, sw, W, archetype_names=ARCH,
                               c=4, m=M, alpha=ALPHA, exact_ao=False)
print(f"[B] fixed-exponent vs reported (exact) memberships: max|diff| = "
      f"{np.abs(Us_leg-reported).max():.2e}  (nonzero by design)")

V, U, Us, h = wss_ifcm(X, P, PIM, sw, W, archetype_names=ARCH,
                       c=4, m=M, alpha=ALPHA, exact_ao=True)
lab = Us.argmax(1); dom = np.array(ARCH)[lab]
monotone = bool(np.all(np.diff(h) <= 1e-9))
print(f"[C] exact updates: iters={len(h)}  monotone={monotone}")
print(f"[C] sizes = { {a: int((dom == a).sum()) for a in ARCH} }")
print(f"[C] mean dominance = {Us.max(1).mean():.4f}; %graded(<0.5) = "
      f"{100*(Us.max(1) < 0.5).mean():.1f}%")
print(f"[C] concordance ARI(exact vs fixed-exponent) = "
      f"{adjusted_rand_score(lab, Us_leg.argmax(1)):.4f}; "
      f"moved = {(lab != Us_leg.argmax(1)).sum()}/{N}")
if not monotone:
    problems.append("C: objective increased")
if np.bincount(lab, minlength=4).tolist() != REPORTED_SIZES:
    problems.append("C: archetype sizes differ from the reported ones")
if np.abs(Us - reported).max() > 1e-9:
    problems.append("C: memberships differ from outputs/memberships.csv")

pib = PIM.mean(1)
diff = X[:, None, :] - V[None, :, :]
Dq = (w[None, None, :] * diff**2).sum(2) + EPS
rat = Dq[:, :, None] / Dq[:, None, :]
Uf = 1.0/((rat**(1.0/(M-1.0))).sum(2)+EPS); Uf /= Uf.sum(1, keepdims=True)+EPS
soft = np.clip(Uf, EPS, 1)**((1.0/(1.0+pib))[:, None])
soft /= soft.sum(1, keepdims=True)+EPS
mi = 1.0+(M-1.0)*(1.0+pib)
direct = 1.0/((rat**((1.0/(mi-1.0))[:, None, None])).sum(2)+EPS)
direct /= direct.sum(1, keepdims=True)+EPS
dev = np.abs(soft-direct).max()
print(f"[A] softened fixed-m membership vs per-household-fuzzifier membership: "
      f"max|diff| = {dev:.2e}")
if dev > 1e-9:
    problems.append("A: identity does not hold")

print("[D] leave-one-feature-out ARIs (Saaty sub-matrix re-weighting):")
for d_ in range(7):
    ix = [k for k in range(7) if k != d_]
    w6 = ahp_weights(SAATY[np.ix_(ix, ix)])[0]
    _, _, Ud, _ = wss_ifcm(X[:, ix], P[:, ix], PIM[:, ix], sw, np.diag(w6),
                           archetype_names=ARCH, c=4, m=M, alpha=ALPHA, exact_ao=True)
    print(f"    drop {FEATURES[d_]:18s}: {adjusted_rand_score(lab, Ud.argmax(1)):.3f}")

hit = NU < 1e-12
print(f"[E] entries at the mu+pi=1 boundary: {int(hit.sum())}/{hit.size} "
      f"({100*hit.mean():.1f}%); households affected: {int(hit.any(1).sum())}")

GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0]
print("[F] single start vs best of 20 starts (prototypes + noise, different seeds):")
for a_ in GRID:
    _, _, U1, _ = wss_ifcm(X, P, PIM, sw, W, archetype_names=ARCH,
                           c=4, m=M, alpha=a_, exact_ao=True)
    _, _, Ub, _, fin = wss_ifcm_multistart(X, P, PIM, sw, W, n_starts=20,
                                           archetype_names=ARCH, c=4, m=M,
                                           alpha=a_, exact_ao=True)
    print(f"    alpha={a_}: sizes {np.bincount(Ub.argmax(1), minlength=4).tolist()}, "
          f"ARI(single vs best) = {adjusted_rand_score(U1.argmax(1), Ub.argmax(1)):.3f}, "
          f"distinct solutions = {len({round(j, 4) for j in fin})}")

SEEDS = [42] + [s for s in range(21) if s != 42][:19]
rises, worst = 0, -np.inf
for a_ in GRID:
    for s_ in SEEDS:
        h_ = wss_ifcm(X, P, PIM, sw, W, archetype_names=ARCH, c=4, m=M,
                      alpha=a_, seed=s_, exact_ao=True)[3]
        step = np.diff(h_)
        rises += int(np.any(step > 1e-12)); worst = max(worst, float(step.max()))
print(f"[G] exact-update descent: objective rose in {rises} of {len(GRID) * len(SEEDS)} runs "
      f"(alpha grid x 20 starts); largest single-step change = {worst:.2e}")
if rises:
    problems.append("G: objective rose in some runs")

print("\nRESULT: " + ("all checks passed" if not problems else "FAILED - " + "; ".join(problems)))
sys.exit(1 if problems else 0)
