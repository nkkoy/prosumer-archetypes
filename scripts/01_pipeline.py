"""Build the features and hesitation from the raw Ausgrid files, fit wssIFCM and run the robustness checks."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (OUT, FEATURES, ARCH, SAATY, PROTO, M, PI_MAX, MIN_DAYS,
                    load_days, daily_features, rel)
from wssifcm_core import (simple_fcm, partition_coefficient, partition_entropy,
                          modified_partition_coefficient, scaled_partition_entropy,
                          xie_beni_index, wss_ifcm, ahp_weights,
                          topsis, kmeans_ari_baseline)

warnings.filterwarnings('ignore')
np.random.seed(42)
OUT.mkdir(exist_ok=True)
ARCHETYPES = ARCH


def banner(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def loocv_stability(Xm, Pp, pim, sw, Wm, names, alpha, lab_full):
    N = len(Xm); tot = 0; unch = 0; flips = {}
    for i in range(N):
        keep = [j for j in range(N) if j != i]
        _, _, Usl, _ = wss_ifcm(Xm[keep], Pp, pim[keep], sw[keep], Wm,
                                archetype_names=names, c=len(names), m=M, alpha=alpha)
        lab = Usl.argmax(axis=1)
        for r, j in enumerate(keep):
            tot += 1
            if lab[r] == lab_full[j]:
                unch += 1
            else:
                flips[j] = flips.get(j, 0) + 1
    return 100.0 * unch / tot, flips


banner("STAGE 1 - READ AUSGRID HALF-HOURLY DATA")
days = load_days(verbose=True, check_hash=True)
raw, time_cols, capacity = days.raw, days.time_cols, days.capacity
print(f"  Detected {len(time_cols)} interval columns: {time_cols[0]} ... {time_cols[-1]}")
n_bad = int(raw['date'].isna().sum())
print(f"  Date parse: {n_bad} unparseable rows (coalesced two formats across files)")
print(f"  Customers: {raw['Customer'].nunique()} | "
      f"Categories: {sorted(raw['Consumption Category'].dropna().unique())}")
print(f"  Date range: {raw['date'].min().date()} -> {raw['date'].max().date()}")
print(f"  PV capacity (kW): min {capacity.min():.2f}, median {capacity.median():.2f}, max {capacity.max():.2f}")

banner("STAGE 2/3 - COMPLETE DAYS + DAILY FEATURES")
GC, GG, CL = days.GC, days.GG, days.CL
print(f"  GC rows: {len(GC):,} | GG rows: {len(GG):,} | CL rows: {len(CL):,} "
      f"({CL.index.get_level_values('Customer').nunique()} homes have a controlled-load circuit)")

daily = daily_features(days)
daily['_valid'] = days.valid

days_per_cust = daily.groupby(daily.index.get_level_values('Customer'))['_valid'].sum()
keep = days_per_cust[days_per_cust >= MIN_DAYS].index

dv = daily[daily['_valid']].drop(columns='_valid')
cust = dv.index.get_level_values('Customer')
mu_raw = dv.groupby(cust).median()
q1, q3 = dv.groupby(cust).quantile(0.25), dv.groupby(cust).quantile(0.75)
disp = (q3 - q1) / (mu_raw.abs() + 1e-9)

mu_raw = mu_raw.loc[mu_raw.index.intersection(keep)]
disp = disp.loc[mu_raw.index]
mu_raw = mu_raw.fillna(mu_raw.median())
disp = disp.fillna(disp.median())
missing_share = (1.0 - days_per_cust / days_per_cust.max()).reindex(mu_raw.index)
households = mu_raw.index

print(f"  Households retained (>= {MIN_DAYS} complete days): {len(households)} / {raw['Customer'].nunique()}")
print(f"  Complete household-days: {int(daily['_valid'].sum()):,} "
      f"({100 * daily['_valid'].mean():.1f}% of {len(daily):,})")
print("\n  Household medians of the daily features (before scaling):")
print(mu_raw[FEATURES].describe().round(3).to_string())

banner("STAGE 4 - INTUITIONISTIC FUZZY SET CONSTRUCTION (mu / pi / nu)")
mu = pd.DataFrame(MinMaxScaler().fit_transform(mu_raw[FEATURES].values),
                  index=households, columns=FEATURES)
disp_norm = disp[FEATURES].rank(pct=True).fillna(0.5)
miss_norm = missing_share.rank(pct=True).fillna(0.5)
pi_raw = 0.7 * disp_norm.values + 0.3 * miss_norm.values[:, None]
pi = pd.DataFrame(MinMaxScaler((0, PI_MAX)).fit_transform(pi_raw),
                  index=households, columns=FEATURES)

mu_v, pi_v = mu.values.copy(), pi.values.copy()
tot = mu_v + pi_v; over = tot > 1.0
mu_v[over] /= tot[over]; pi_v[over] /= tot[over]
mu = pd.DataFrame(mu_v, index=households, columns=FEATURES)
pi = pd.DataFrame(pi_v, index=households, columns=FEATURES)
nu = pd.DataFrame(np.clip(1 - mu_v - pi_v, 0, None), index=households, columns=FEATURES)

offdiag = (np.abs(np.corrcoef(mu.values.T)).sum() - 7) / (7 * 6)
print(f"  mu in [{mu.values.min():.3f}, {mu.values.max():.3f}]  "
      f"pi in [{pi.values.min():.3f}, {pi.values.max():.3f}]  "
      f"nu in [{nu.values.min():.3f}, {nu.values.max():.3f}]")
print(f"  Max |mu+pi+nu-1| = {np.abs(mu.values + pi.values + nu.values - 1).max():.2e}  "
      f"(IFS constraint satisfied)")
print(f"  Mean off-diagonal |r| (mu space) = {offdiag:.3f}  "
      f"({'well-differentiated' if offdiag < 0.6 else 'check collinearity'})")

banner("STAGE 5 - AHP FEATURE WEIGHTS (row geometric mean)")
saaty = SAATY
w_ahp, CR = ahp_weights(saaty)
print(f"  Consistency ratio CR = {CR:.4f}  ({'OK (<0.10)' if CR < 0.10 else 'REVISE (>=0.10)'})")
for k, f in enumerate(FEATURES):
    print(f"    {f:18s} w = {w_ahp[k]:.4f}")
W = np.diag(w_ahp)

banner("STAGE 6 - ARCHETYPE PROTOTYPES (author-specified, Table 3)")
prototypes = pd.DataFrame(PROTO, index=ARCHETYPES, columns=FEATURES)
print(prototypes.round(2).to_string())
P = prototypes.values

banner("STAGE 7 - EXTERNAL CHECK SIGNAL (installed PV-capacity quartiles)")
cap_q = pd.qcut(capacity.reindex(households), 4,
                labels=['Q1', 'Q2', 'Q3', 'Q4'])
print(f"  PV-capacity quartile counts: {cap_q.value_counts().sort_index().to_dict()}")

banner("STAGE 8 - VALIDITY SWEEP + wssIFCM")
X = mu.values
sweep_c = []
print("  c-sweep (m=2.0):")
for cc in [2, 3, 4, 5, 6]:
    V_, U_ = simple_fcm(X, cc, m=M)
    row = dict(c=cc, PC=partition_coefficient(U_), PE=partition_entropy(U_),
               XB=xie_beni_index(X, U_, V_, W),
               MPC=modified_partition_coefficient(U_), PEB=scaled_partition_entropy(U_))
    sweep_c.append(row)
    print(f"    c={cc}: PC={row['PC']:.4f}  PE={row['PE']:.4f}  XB={row['XB']:.4f}  "
          f"MPC={row['MPC']:.4f}  PEB={row['PEB']:.4f}")
print("  m-sweep (c=4):")
for mm in [1.5, 2.0, 2.5, 3.0]:
    V_, U_ = simple_fcm(X, 4, m=mm)
    print(f"    m={mm}: PC={partition_coefficient(U_):.4f}  PE={partition_entropy(U_):.4f}")

s_w = np.ones(len(X))
alpha_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0]
res = {}
for a in alpha_grid:
    V, U, Us, _ = wss_ifcm(X, P, pi.values, s_w, W, archetype_names=ARCHETYPES,
                           c=4, m=M, alpha=a)
    lab = Us.argmax(axis=1)
    res[a] = dict(V=V, U=U, Us=Us, PC=partition_coefficient(U),
                  XB=xie_beni_index(X, U, V, W), lab=lab, nuniq=len(np.unique(lab)))

base = res[0.0]['lab']
conc = {a: r for a, r in res.items()
        if a > 0 and r['nuniq'] >= 3 and adjusted_rand_score(base, r['lab']) >= 0.80}
if conc:
    xb_best = min(r['XB'] for r in conc.values())
    adm = {a: r for a, r in conc.items() if r['XB'] <= xb_best * 1.15}
    best_alpha = max(adm) if adm else max(conc)
    sel = "two-stage rule (agreement, then Xie-Beni bound)"
else:
    best_alpha = 0.0
    sel = "fallback (prototypes as initialisation anchors only)"
print(f"\n  alpha selection [{sel}]:")
for a in alpha_grid:
    flag = " <- selected" if a == best_alpha else ""
    ari_a = adjusted_rand_score(base, res[a]['lab'])
    print(f"    alpha={a:4.1f}: ARI(vs 0)={ari_a:.3f}  PC={res[a]['PC']:.4f}  "
          f"XB={res[a]['XB']:.4f}  clusters={res[a]['nuniq']}{flag}")

fin = res[best_alpha]
V_final, U_final, Ustar = fin['V'], fin['U'], fin['Us']
centroids = pd.DataFrame(V_final, index=ARCHETYPES, columns=FEATURES)
dom = np.array(ARCHETYPES)[Ustar.argmax(axis=1)]
membership = pd.DataFrame(Ustar, index=households, columns=ARCHETYPES)
membership['dominant_archetype'] = dom
membership['dominance_strength'] = Ustar.max(axis=1)
print(f"\n  Cluster sizes (alpha={best_alpha}): "
      f"{ {a: int((dom == a).sum()) for a in ARCHETYPES} }")
print(f"  Mean dominance strength: {Ustar.max(axis=1).mean():.3f}")

ct = pd.crosstab(pd.Series(dom, index=households, name='archetype'), cap_q)
print("\n  Archetype x PV-capacity quartile (external check; capacity is not a feature):")
print(ct.to_string())

banner("STAGE 9 - ROBUSTNESS CHECKS")
ari, sil_km, sil_fcm, km_arch = kmeans_ari_baseline(X, P, w_ahp, dom, ARCHETYPES)
print(f"  (a) K-Means vs wssIFCM:  ARI = {ari:.4f}  | silhouette KM={sil_km:.3f}, FCM={sil_fcm:.3f}")

lab_full = Ustar.argmax(axis=1)
V0, U0, Us0, _ = wss_ifcm(X, P, np.zeros_like(pi.values), s_w, W,
                          archetype_names=ARCHETYPES, c=4, m=M, alpha=best_alpha)
ari_pi = adjusted_rand_score(lab_full, Us0.argmax(1))
moved = int((Us0.argmax(1) != lab_full).sum())
mean_max_full, mean_max_abl = float(Ustar.max(1).mean()), float(Us0.max(1).mean())
print(f"  (b) Hesitation ablation (pi -> 0):  ARI = {ari_pi:.4f};  "
      f"{moved}/{len(X)} households change archetype")
print(f"      mean max-membership {mean_max_full:.3f} (with pi) -> {mean_max_abl:.3f} (pi=0)")

loo_pct, loo_flips = loocv_stability(X, P, pi.values, s_w, W, ARCHETYPES, best_alpha, lab_full)
print(f"  (c) Leave-one-out ({len(X)} refits):  "
      f"{loo_pct:.1f}% retained-household assignments unchanged")
if loo_flips:
    j0 = max(loo_flips, key=loo_flips.get); sm = np.sort(Ustar[j0])[::-1]
    print(f"      {len(loo_flips)} households ever reassigned; most frequent: {households[j0]} "
          f"({loo_flips[j0]}/{len(X)} runs, top-two membership gap {sm[0] - sm[1]:.3f})")

LADDER = np.array([1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2, 1, 2, 3, 4, 5, 6, 7, 8, 9])
triu = [(i, j) for i in range(7) for j in range(i + 1, 7)]
lever = sorted(triu, key=lambda ij: abs(np.log(saaty[ij])), reverse=True)[:4]
sens = []
for (i, j) in lever:
    k = int(np.argmin(np.abs(LADDER - saaty[i, j])))
    for step in (+1, -1):
        A2 = saaty.copy()
        val = LADDER[min(max(k + step, 0), len(LADDER) - 1)]
        A2[i, j] = val; A2[j, i] = 1.0 / val
        w2 = ahp_weights(A2)[0]
        _, _, Us2, _ = wss_ifcm(X, P, pi.values, s_w, np.diag(w2),
                                archetype_names=ARCHETYPES, c=4, m=M, alpha=best_alpha)
        sens.append(adjusted_rand_score(lab_full, Us2.argmax(1)))
rng = np.random.RandomState(42)
for _ in range(50):
    w2 = rng.dirichlet(w_ahp * 100)
    _, _, Us2, _ = wss_ifcm(X, P, pi.values, s_w, np.diag(w2),
                            archetype_names=ARCHETYPES, c=4, m=M, alpha=best_alpha)
    sens.append(adjusted_rand_score(lab_full, Us2.argmax(1)))
sens = np.array(sens)
print(f"  (d) Weight sensitivity ({len(sens)} perturbations = 8 Saaty-step + 50 Dirichlet):  "
      f"ARI vs full median={np.median(sens):.3f}, min={sens.min():.3f}, "
      f"share>=0.80: {100 * (sens >= 0.80).mean():.0f}%")

lofo = {}
print("  (e) Leave-one-feature-out (Saaty sub-matrix re-weighting):")
for drop_ in range(7):
    ix = [k for k in range(7) if k != drop_]
    w_sub = ahp_weights(saaty[np.ix_(ix, ix)])[0]
    _, _, Ud, _ = wss_ifcm(X[:, ix], P[:, ix], pi.values[:, ix], s_w, np.diag(w_sub),
                           archetype_names=ARCHETYPES, c=4, m=M, alpha=best_alpha)
    lofo[FEATURES[drop_]] = round(float(adjusted_rand_score(lab_full, Ud.argmax(1))), 3)
    print(f"      drop {FEATURES[drop_]:18s}: ARI vs full = {lofo[FEATURES[drop_]]:.3f}")

banner("STAGE 10 - WEIGHTED TOPSIS RANKING")
engaged = [a for a in ARCHETYPES if a != 'Passive Exporter']
fpis = prototypes.loc[engaged].max(axis=0).values
fnis = prototypes.loc['Passive Exporter'].values
cc, dpl, dmin = topsis(X, w_ahp, fpis, fnis)
topsis_df = (pd.DataFrame({'Customer': households, 'CC': cc, 'd_plus': dpl,
                           'd_minus': dmin, 'dominant_archetype': dom})
             .sort_values('CC', ascending=False).reset_index(drop=True))
topsis_df['rank'] = range(1, len(topsis_df) + 1)
print("  Top 8 (closest to the engaged ideal):")
print(topsis_df.head(8).round(4).to_string(index=False))
print("  Bottom 3:")
print(topsis_df.tail(3).round(4).to_string(index=False))
print("  Mean CC by archetype:\n"
      + topsis_df.groupby('dominant_archetype')['CC'].mean().round(3).to_string())

banner("STAGE 10b - GRANULARITY CHECK: THREE CLUSTERS")
pdist = {(i, j): float(np.sum(np.diag(W) * (P[i] - P[j]) ** 2))
         for i in range(4) for j in range(i + 1, 4)}
closest = min(pdist, key=pdist.get)
print(f"  Closest prototype pair (AHP-weighted): "
      f"{ARCHETYPES[closest[0]]} & {ARCHETYPES[closest[1]]} (d^2={pdist[closest]:.4f}) -> merged")

ARCH3 = ['Passive/Grid-Reliant', 'Active Self-Optimizer', 'Flexible Responder']
P3 = np.vstack([prototypes.loc[['Passive Exporter', 'Grid-Dependent Prosumer']].mean().values,
                prototypes.loc['Active Self-Optimizer'].values,
                prototypes.loc['Flexible Responder'].values])
V3, U3, Us3, _ = wss_ifcm(X, P3, pi.values, s_w, W, archetype_names=ARCH3,
                          c=3, m=M, alpha=best_alpha)
dom3 = np.array(ARCH3)[Us3.argmax(1)]
pc3, pe3, xb3 = partition_coefficient(U3), partition_entropy(U3), xie_beni_index(X, U3, V3, W)
xb4 = xie_beni_index(X, U_final, V_final, W)
print(f"  c=3 validity:  PC={pc3:.4f}  PE={pe3:.4f}  XB={xb3:.4f}    "
      f"(c=4: PC={partition_coefficient(U_final):.4f}  XB={xb4:.4f})")
print(f"  c=3 cluster sizes: { {a: int((dom3 == a).sum()) for a in ARCH3} }")

loo3_pct, loo3_flips = loocv_stability(X, P3, pi.values, s_w, W, ARCH3, best_alpha, Us3.argmax(1))
print(f"  c=3 leave-one-out: {loo3_pct:.1f}% unchanged ({len(loo3_flips)} households ever flip)")

ari_43 = adjusted_rand_score(dom, dom3)
ctab = pd.crosstab(pd.Series(dom, index=households, name='c=4'),
                   pd.Series(dom3, index=households, name='c=3')).reindex(
    index=ARCHETYPES, columns=ARCH3, fill_value=0)
print(f"  ARI(c=4 vs c=3) = {ari_43:.4f}")
print("  Cross-tab of the four archetypes against the three clusters:")
print(ctab.to_string())

banner("STAGE 11 - OUTPUTS")
pd.concat({'mu': mu, 'pi': pi, 'nu': nu}, axis=1).to_csv(OUT / 'household_ifs.csv')
membership.to_csv(OUT / 'memberships.csv')
centroids.to_csv(OUT / 'archetype_centroids.csv')
topsis_df.to_csv(OUT / 'topsis_ranking.csv', index=False)
mu_raw[FEATURES].to_csv(OUT / 'raw_features.csv')
pd.DataFrame(sweep_c).to_csv(OUT / 'validity_sweep.csv', index=False)
pd.DataFrame(Us3, index=households, columns=ARCH3).assign(dominant_c3=dom3).to_csv(
    OUT / 'memberships_c3.csv')
summary = {
    'n_households': int(len(households)),
    'estimator': 'exact_ao',
    'selected_alpha': float(best_alpha),
    'cluster_sizes': {a: int((dom == a).sum()) for a in ARCHETYPES},
    'mean_dominance_strength': float(Ustar.max(axis=1).mean()),
    'kmeans_ari': ari, 'kmeans_silhouette': sil_km, 'wssifcm_silhouette': sil_fcm,
    'hesitation_ablation_ari': float(ari_pi), 'hesitation_moved': moved,
    'ablation_mean_max_with_pi': mean_max_full, 'ablation_mean_max_pi0': mean_max_abl,
    'loocv_pct_unchanged': float(loo_pct), 'loocv_n_households_ever_flipped': len(loo_flips),
    'weight_sensitivity': {'median_ari': float(np.median(sens)), 'min_ari': float(sens.min()),
                           'share_ge_080': float((sens >= 0.80).mean()), 'n_perturbations': int(len(sens))},
    'leave_one_feature_out_ari': lofo,
    'robustness_c3': {'PC': float(pc3), 'PE': float(pe3), 'XB': float(xb3),
                      'cluster_sizes': {a: int((dom3 == a).sum()) for a in ARCH3},
                      'loocv_pct_unchanged': float(loo3_pct), 'ari_c4_vs_c3': float(ari_43)},
    'ahp_CR': CR, 'ahp_weights': dict(zip(FEATURES, [float(x) for x in w_ahp])),
}
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
print(f"  Wrote 7 CSVs + summary.json to {rel(OUT)}/")

banner("PIPELINE COMPLETE")
print(f"  {len(households)} households -> 4 archetypes")
