"""Compare wssIFCM with eight other clustering methods (Table 6 of the manuscript)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, FEATURES, ARCH, SAATY, PROTO, read_ifs, rel
from wssifcm_core import simple_fcm, wss_ifcm, ahp_weights, kmeans_ari_baseline

ifs = read_ifs()
X = ifs['mu'][FEATURES].values
PIM = ifs['pi'][FEATURES].values
N = len(X)
best_alpha = json.loads((OUT / 'summary.json').read_text())['selected_alpha']

w = ahp_weights(SAATY)[0]
W, Weq = np.diag(w), np.diag(np.ones(7) / 7)
P = PROTO
P_rand = np.random.RandomState(0).uniform(0, 1, (4, 7))
Xw = X * np.sqrt(w)
sw = np.ones(N)


def heuristic(Xs):
    ssr, cls = Xs[:, 1], Xs[:, 6]
    return (2 * (ssr > np.median(ssr)) + (cls > np.median(cls))).astype(int)


# Sugeno-class complement with mu* = mu + pi; isolates internal hesitation and is
# not Chaira's (2011) exact algorithm.
def ifcm_chaira(Xs, c=4, m=2.0, lam=1.0, max_iter=300, tol=1e-5, seed=0):
    rng = np.random.RandomState(seed)
    U = rng.dirichlet(np.ones(c), size=len(Xs))
    for _ in range(max_iter):
        nu = (1 - U) / (1 + lam * U)
        pi = np.clip(1 - U - nu, 0, None)
        Ustar = U + pi
        um = Ustar ** m
        V = (um.T @ Xs) / (um.sum(0)[:, None] + 1e-12)
        D = np.linalg.norm(Xs[:, None, :] - V[None, :, :], axis=2) + 1e-12
        Un = 1.0 / np.sum((D[:, :, None] / D[:, None, :]) ** (2 / (m - 1)), axis=2)
        if np.linalg.norm(Un - U) < tol:
            U = Un; break
        U = Un
    nu = (1 - U) / (1 + lam * U)
    pi = np.clip(1 - U - nu, 0, None)
    Ustar = U + pi
    Ustar = Ustar / Ustar.sum(1, keepdims=True)
    return Ustar.argmax(1), Ustar


def labels_of(name, Xs, Xws, pims):
    swn = np.ones(len(Xs))
    if name == 'wssIFCM':
        _, _, Us, _ = wss_ifcm(Xs, P, pims, swn, W, archetype_names=ARCH, c=4, alpha=best_alpha)
        return Us.argmax(1), Us
    if name == 'wssIFCM (equal wt)':
        _, _, Us, _ = wss_ifcm(Xs, P, pims, swn, Weq, archetype_names=ARCH, c=4, alpha=best_alpha)
        return Us.argmax(1), Us
    if name == 'Unsup. IFCM (ours)':
        _, _, Us, _ = wss_ifcm(Xs, P_rand, pims, swn, W, archetype_names=ARCH, c=4, alpha=0.0)
        return Us.argmax(1), Us
    if name == 'IFCM (Chaira)':
        return ifcm_chaira(Xws, c=4)
    if name == 'FCM (weighted)':
        _, U = simple_fcm(Xws, 4)
        return U.argmax(1), U
    if name == 'K-means':
        return KMeans(4, n_init=10, random_state=0).fit_predict(Xws), None
    if name == 'Ward':
        return AgglomerativeClustering(4, linkage='ward').fit_predict(Xws), None
    if name == 'GMM':
        g = GaussianMixture(4, random_state=0, reg_covar=1e-4).fit(Xws)
        return g.predict(Xws), g.predict_proba(Xws)
    if name == 'Binary heuristic':
        return heuristic(Xs), None


METHODS = ['wssIFCM', 'IFCM (Chaira)', 'Unsup. IFCM (ours)', 'FCM (weighted)',
           'wssIFCM (equal wt)', 'GMM', 'K-means', 'Ward', 'Binary heuristic']
SOFT = {'wssIFCM', 'IFCM (Chaira)', 'Unsup. IFCM (ours)', 'FCM (weighted)',
        'wssIFCM (equal wt)', 'GMM'}

lab, soft, dom = {}, {}, {}
for m in METHODS:
    lab[m], soft[m] = labels_of(m, X, Xw, PIM)
    if soft[m] is not None:
        d = soft[m].max(1)
        dom[m] = (float(d.mean()), float((d < 0.5).mean()))
    else:
        dom[m] = (1.0, 0.0)
ref = lab['wssIFCM']

us = soft['IFCM (Chaira)']
print(f"IFCM (internal pi) check: rows sum to 1 (max|dev|={np.abs(us.sum(1)-1).max():.1e}), "
      f"membership in [{us.min():.3f},{us.max():.3f}]")

B, frac = 100, 0.8
rng = np.random.RandomState(42)
stab = {m: [] for m in METHODS}
for b in range(B):
    idx = np.sort(rng.choice(N, int(frac * N), replace=False))
    for m in METHODS:
        try:
            ls, _ = labels_of(m, X[idx], Xw[idx], PIM[idx])
            stab[m].append(adjusted_rand_score(lab[m][idx], ls))
        except Exception:
            pass
stab = {m: float(np.mean(v)) if v else float('nan') for m, v in stab.items()}

rows = []
for m in METHODS:
    sil = silhouette_score(Xw, lab[m]) if len(np.unique(lab[m])) > 1 else float('nan')
    rows.append({'method': m, 'type': 'soft' if m in SOFT else 'crisp',
                 'ARI_vs_wssIFCM': round(adjusted_rand_score(ref, lab[m]), 3),
                 'silhouette_w': round(sil, 3),
                 'mean_dominance': round(dom[m][0], 3),
                 'pct_dom_lt_0.5': round(100 * dom[m][1], 0),
                 'stability_subsample': round(stab[m], 3)})
tab = pd.DataFrame(rows).set_index('method')
OUT.mkdir(exist_ok=True)
tab.to_csv(OUT / 'baselines_comparison.csv')
print("\n" + "=" * 96)
print("BASELINE COMPARISON (Table 6)")
print("=" * 96)
print(tab.to_string())


def ari(a, b): return adjusted_rand_score(lab[a], lab[b])


print("\nDESIGN CHOICES (each contrast isolates one component):")
print("  hesitation pi  : FCM(weighted)[no pi] vs Unsup.IFCM(ours)[+pi], both prototype-free")
print(f"                   graded {dom['FCM (weighted)'][1]*100:.0f}% -> {dom['Unsup. IFCM (ours)'][1]*100:.0f}%, "
      f"ARI between them = {ari('FCM (weighted)','Unsup. IFCM (ours)'):.3f}")
print(f"  AHP weighting  : wssIFCM vs wssIFCM(equal wt), ARI = {ari('wssIFCM','wssIFCM (equal wt)'):.3f}")
print(f"  prototypes     : wssIFCM vs Unsup.IFCM(ours), ARI = {ari('wssIFCM','Unsup. IFCM (ours)'):.3f}")
print(f"  hesitation src : Unsup.IFCM(ours)[external pi] vs IFCM(Chaira)[internal pi], both prototype-free, "
      f"ARI = {ari('Unsup. IFCM (ours)','IFCM (Chaira)'):.3f}")

print("\nGaussian mixture, mean max posterior and % graded by covariance type (weighted space):")
for cov in ['full', 'tied', 'diag', 'spherical']:
    g = GaussianMixture(4, covariance_type=cov, random_state=0, reg_covar=1e-4).fit(Xw)
    pp = g.predict_proba(Xw)
    print(f"  {cov:10s}: mean max posterior={pp.max(1).mean():.3f}  %graded={(pp.max(1)<0.5).mean()*100:4.0f}%")

ari_b = kmeans_ari_baseline(X, P, w, np.array(ARCH)[ref], ARCH)[0]
print(f"\nK-means ARI: this table = {adjusted_rand_score(ref, lab['K-means']):.3f}"
      f"  |  01_pipeline.py check = {ari_b:.3f}  (the two should match)")

print(f"\nWrote: {rel(OUT / 'baselines_comparison.csv')}")
