"""Recompute the reported numbers and compare them with the manuscript."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import OUT, FEATURES, SHORT, ARCH, SAATY, PROTO, read_ifs, rel
from wssifcm_core import (wss_ifcm, simple_fcm, ahp_weights, xie_beni_index,
                          partition_coefficient, kmeans_ari_baseline, topsis)

REPORTED = HERE / 'reported_values.json'
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 5.0]

PASS, FAIL = [], []


def check(name, got, want, tol=5e-3):
    if isinstance(want, (int, np.integer)) and isinstance(got, (int, np.integer)):
        ok = int(got) == int(want)
    else:
        ok = abs(float(got) - float(want)) <= tol
    (PASS if ok else FAIL).append((name, got, want))
    print(f"  {'OK  ' if ok else 'FAIL'} {name:<44} got={got}  reported={want}")
    return ok


def fit(X, pi, W, alpha=0.3, c=4, proto=PROTO, names=ARCH, exact=True, seed=42):
    return wss_ifcm(X, proto[:c], pi, np.ones(len(X)), W,
                    archetype_names=names, c=c, m=2.0, alpha=alpha,
                    exact_ao=exact, seed=seed)


def main():
    print(f"reported values: {rel(REPORTED)}")
    rep = json.loads(REPORTED.read_text(encoding='utf-8'))
    ifs = read_ifs()
    X = ifs['mu'][FEATURES].values
    PI = ifs['pi'][FEATURES].values
    cust = ifs.index.astype(int)
    w, CR = ahp_weights(SAATY)
    W = np.diag(w)

    print("\n== AHP weighting (Sec. 3.4, Table 2) ==")
    check("CR", round(float(CR), 6), rep['ahp']['CR'], 1e-4)
    for j, f in enumerate(FEATURES):
        check(f"w[{f}]", round(float(w[j]), 4), rep['ahp']['weights'][f], 1e-3)

    print("\n== reported fit (exact updates, alpha=0.3, c=4) ==")
    V, U, Us, hist = fit(X, PI, W)
    lab = Us.argmax(1)
    sizes = {a: int((lab == k).sum()) for k, a in enumerate(ARCH)}
    for a in ARCH:
        check(f"size[{a}]", sizes[a], rep['cluster_sizes'][a])
    dom = Us.max(1)
    check("mean dominance", round(float(dom.mean()), 4), rep['mean_dominance_strength'])
    check("% graded (<0.5)", round(float((dom < 0.5).mean() * 100), 1),
          rep['pct_dominance_below_0.5'], 0.15)
    check("iterations", len(hist), rep['solver']['iterations'])
    check("objective increases", int((np.diff(hist) > 1e-12).sum()),
          rep['solver']['objective_increases'])
    check("PC (c=4, plain U)", round(float(partition_coefficient(U)), 4),
          rep['partition_coefficient_c4'])
    check("XB c4 anchored", round(float(xie_beni_index(X, Us, V, W)), 4),
          rep['xie_beni']['c4_supervised_exact'], 1e-2)

    print("\n== softening identity (exact membership == softened FCM, Eq. 11) ==")
    pib = PI.mean(1)
    soft = U ** (1/(1+pib))[:, None]
    soft /= soft.sum(1, keepdims=True)
    check("max |softened - exact|", float(np.abs(soft - Us).max()), 0.0, 1e-9)

    print("\n== centroids (Fig. 3) ==")
    for k, a in enumerate(ARCH):
        for j, nm in enumerate(SHORT):
            check(f"V[{a[:3]}][{nm}]", round(float(V[k, j]), 4),
                  rep['centroids'][a][j], 1e-3)

    print("\n== anchoring-strength selection (alpha grid, Sec. 4.2) ==")
    _, _, Us0, _ = fit(X, PI, W, alpha=0.0)
    base = Us0.argmax(1)
    for a in ALPHA_GRID[1:]:
        _, _, Ua, _ = fit(X, PI, W, alpha=a)
        ari = adjusted_rand_score(base, Ua.argmax(1))
        check(f"ARI(alpha={a} vs 0)", round(float(ari), 3),
              rep['alpha_grid_ari_vs_0'][str(a)], 6e-3)
    Vu, _, Usu, _ = fit(X, PI, W, alpha=0.0)
    check("XB unanchored (alpha=0)", round(float(xie_beni_index(X, Usu, Vu, W)), 3),
          1.174, 1e-2)

    print("\n== cluster-number sweep (plain FCM, Fig. 2) ==")
    xb = {}
    for c in range(2, 7):
        Vc, Uc = simple_fcm(X, c=c, m=2.0)
        xb[c] = float(xie_beni_index(X, Uc, Vc, W))
    check("sweep argmin c", int(min(xb, key=xb.get)), 3)
    check("XB c=3 (sweep)", round(xb[3], 4), 0.5422, 2e-3)
    check("XB c=4 (sweep)", round(xb[4], 4), 1.3257, 5e-3)

    print("\n== hesitation ablation (pi = 0) ==")
    _, _, Us_p0, _ = fit(X, np.zeros_like(PI), W)
    lab0 = Us_p0.argmax(1)
    check("ablation ARI", round(float(adjusted_rand_score(lab, lab0)), 4),
          rep['hesitation_ablation_ari'], 1e-2)
    check("households moved", int((lab != lab0).sum()), rep['hesitation_moved'])
    check("mean dominance pi=0", round(float(Us_p0.max(1).mean()), 4),
          rep['ablation_mean_max_pi0'])
    keep = lab == lab0
    r = np.corrcoef(pib[keep], (dom - Us_p0.max(1))[keep])[0, 1]
    check("corr(pi_bar, signed dominance change)", round(float(r), 2), -0.47, 0.01)
    check("n unchanged households", int(keep.sum()), 294)

    print("\n== crisp baseline (weighted K-means) ==")
    lab_names = np.array(ARCH)[lab]
    ari_km, sil_km, sil_ws = kmeans_ari_baseline(X, PROTO, w, lab_names, ARCH)[:3]
    check("K-means ARI", round(float(ari_km), 4), rep['kmeans_ari'], 1e-2)
    check("K-means silhouette", round(float(sil_km), 3), rep['kmeans_silhouette'], 5e-3)
    check("wssIFCM silhouette", round(float(sil_ws), 3), rep['wssifcm_silhouette'], 5e-3)

    print("\n== estimator concordance (exact vs fixed-exponent centroid step) ==")
    _, _, Us_fx, _ = fit(X, PI, W, exact=False)
    lab_fx = Us_fx.argmax(1)
    check("concordance ARI", round(float(adjusted_rand_score(lab, lab_fx)), 4),
          rep['scheme_concordance']['ari_exact_vs_fixed_exponent'], 1e-2)
    check("households moved", int((lab != lab_fx).sum()),
          rep['scheme_concordance']['households_moved'])

    print("\n== granularity check (c=3, Fig. 5) ==")
    d2p = np.array([[np.sum(w * (PROTO[i] - PROTO[j])**2) if i != j else np.inf
                     for j in range(4)] for i in range(4)])
    i0, j0 = np.unravel_index(d2p.argmin(), d2p.shape)
    merged = np.delete(np.vstack([PROTO, (PROTO[i0] + PROTO[j0]) / 2]),
                       [i0, j0], axis=0)
    order = [2, 0, 1] if merged.shape[0] == 3 else list(range(3))
    P3 = merged[order]
    NAMES3 = ['Passive/Grid-Reliant', 'Active Self-Optimizer', 'Flexible Responder']
    V3, _, Us3, _ = fit(X, PI, W, c=3, proto=P3, names=NAMES3)
    lab3 = Us3.argmax(1)
    s3 = {NAMES3[k]: int((lab3 == k).sum()) for k in range(3)}
    for nm in NAMES3:
        check(f"c3 size[{nm}]", s3[nm], rep['robustness_c3']['cluster_sizes'][nm])
    check("ARI c4 vs c3", round(float(adjusted_rand_score(lab, lab3)), 4),
          rep['robustness_c3']['ari_c4_vs_c3'], 1e-2)
    check("XB c3 anchored", round(float(xie_beni_index(X, Us3, V3, W)), 4),
          rep['robustness_c3']['XB'], 1e-2)
    ct = pd.crosstab(pd.Series([ARCH[i] for i in lab]),
                     pd.Series([NAMES3[i] for i in lab3])).reindex(
                         index=ARCH, columns=NAMES3).fillna(0).astype(int)
    for a in ARCH:
        for c_i in range(3):
            check(f"c3 crosstab[{a[:3]}][{c_i}]", int(ct.loc[a].iloc[c_i]),
                  rep['robustness_c3']['crosstab_c4_rows_x_c3_cols'][a][c_i])

    print("\n== TOPSIS ranking (Table 5, Sec. 4.7) ==")
    engaged = PROTO[[1, 2, 3]]
    cc = topsis(X, w, engaged.max(0), PROTO[0])[0]
    check("CC min", round(float(cc.min()), 2), 0.17, 0.02)
    check("CC max", round(float(cc.max()), 2), 0.66, 0.02)
    check("CC median", round(float(np.median(cc)), 2), 0.41, 0.02)
    for k, (a, want) in enumerate(zip(ARCH, [0.291, 0.493, 0.402, 0.426])):
        check(f"mean CC[{a[:3]}]", round(float(cc[lab == k].mean()), 3), want, 6e-3)
    check("corr(CC, ASO membership)", round(float(np.corrcoef(cc, Us[:, 1])[0, 1]), 2),
          0.62, 0.02)

    print("\n== controlled load and hesitation descriptives (Table 5, Sec. 4.1) ==")
    raw = pd.read_csv(OUT / 'raw_features.csv').set_index('Customer')
    cls_pos = (raw['Controlled_Load'].reindex(cust).values > 0)
    check("households with CLS>0", int(cls_pos.sum()),
          rep['controlled_load_alignment']['households_with_CLS_gt_0'])
    for k, (a, want) in enumerate(zip(ARCH, [8, 20, 7, 72])):
        check(f"CLS>0 in {a[:3]}", int((cls_pos & (lab == k)).sum()), want)
    check("pi_bar mean", round(float(pib.mean()), 3), 0.118, 2e-3)
    check("pi_bar min", round(float(pib.min()), 3), 0.025, 2e-3)
    check("pi_bar max", round(float(pib.max()), 3), 0.210, 2e-3)
    for k, (a, want) in enumerate(zip(ARCH, [0.139, 0.088, 0.121, 0.133])):
        check(f"median pi_bar[{a[:3]}]", round(float(np.median(pib[lab == k])), 3),
              want, 2e-3)

    cap_path = OUT / 'capacity_per_customer.csv'
    if cap_path.exists():
        print("\n== external check: PV capacity quartiles (Sec. 4.5) ==")
        cap = pd.read_csv(cap_path, index_col=0).iloc[:, 0].reindex(cust)
        q = pd.qcut(cap, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        ctc = pd.crosstab(pd.Series([ARCH[i] for i in lab], index=cust), q).reindex(ARCH)
        chi2, p, dof, _ = chi2_contingency(ctc)
        V_c = np.sqrt(chi2 / (ctc.values.sum() * (min(ctc.shape) - 1)))
        check("chi2", round(float(chi2), 2), 31.65, 0.15)
        check("dof", int(dof), 9)
        check("Cramer's V", round(float(V_c), 2), 0.19, 0.01)
        check("p < 0.001", int(p < 0.001), 1)
        # The exact median is 1.775 kWp, reported as 1.78.
        check("median kWp [PE] (manuscript: 1.78)", float(cap[lab == 0].median()), 1.775, 1e-9)
        check("median kWp [ASO]", round(float(cap[lab == 1].median()), 2), 1.20, 0.01)
        check("PE share top quartile (%)",
              round(float((ctc.loc['Passive Exporter', 'Q4'] /
                           ctc.loc['Passive Exporter'].sum()) * 100), 1), 39.7, 0.6)
        check("ASO share lower two (%)",
              round(float((ctc.loc['Active Self-Optimizer', ['Q1', 'Q2']].sum() /
                           ctc.loc['Active Self-Optimizer'].sum()) * 100), 1), 79.3, 0.6)
    else:
        print("\n  SKIP capacity checks: run scripts/02_capacity_check.py first")

    print("\n== weight shares (Sec. 3.4) ==")
    check("w share DLS+PKA+LDF ('two thirds')", round(float(w[[3, 5, 4]].sum()), 3), 0.678, 2e-3)
    check("w share PVY+SSR ('a tenth')", round(float(w[[0, 1]].sum()), 3), 0.102, 2e-3)

    print("\n== hesitation spread (Sec. 4.1) ==")
    check("pi_bar median", round(float(np.median(pib)), 3), 0.119, 2e-3)

    print("\n== prototype share of each centroid at alpha=0.3 (Sec. 4.2) ==")
    mi = 1.0 + (2.0 - 1.0) * (1.0 + pib)
    share = 100 * 0.3 / ((Us ** mi[:, None]).sum(0) + 0.3)
    check("prototype share min (%)", round(float(share.min()), 2), 1.23, 0.02)
    check("prototype share max (%)", round(float(share.max()), 2), 1.54, 0.02)
    check("prototype share below 2% in every centroid", int(share.max() < 2.0), 1)

    print("\n== fuzzifier sensitivity (Sec. 4.4) ==")
    for m_, graded_want, ari_want in [(1.75, 42.33, 0.865), (1.5, 19.33, 0.795)]:
        _, _, Um, _ = wss_ifcm(X, PROTO, PI, np.ones(len(X)), W, archetype_names=ARCH,
                               c=4, m=m_, alpha=0.3, exact_ao=True, seed=42)
        check(f"% graded at m={m_}", round(float((Um.max(1) < 0.5).mean() * 100), 2),
              graded_want, 0.05)
        check(f"ARI m={m_} vs m=2", round(float(adjusted_rand_score(lab, Um.argmax(1))), 3),
              ari_want, 2e-3)

    print("\n== hesitation's effect on centroid weight (Sec. 4.4, abstract) ==")
    w_het, w_ref = Us ** mi[:, None], U ** 2.0
    tot = w_het.sum(1) / w_ref.sum(1)
    gain = ((w_het > w_ref + 1e-12) & (np.arange(4)[None] != lab[:, None])).any(1)
    check("total weight drop, mean (%)", round(float(100 * (1 - tot.mean())), 1), 15.4, 0.1)
    check("total weight drop, max (%)", round(float(100 * (1 - tot.min())), 1), 26.7, 0.1)
    check("households gaining weight on another archetype", int(gain.sum()), 59)

    print("\n== archetype profiles (Sec. 4.3) ==")
    rawc = raw.reindex(cust)[FEATURES]
    med = rawc.groupby(lab).median()
    check("PE lowest coincidence", int(med['Coincidence'].idxmin() == 0), 1)
    check("PE lowest daytime load share", int(med['Daytime_Shift'].idxmin() == 0), 1)
    check("PE lowest load factor", int(med['Load_Factor'].idxmin() == 0), 1)
    check("ASO highest coincidence", int(med['Coincidence'].idxmax() == 1), 1)
    check("ASO highest load factor", int(med['Load_Factor'].idxmax() == 1), 1)
    check("ASO highest peak avoidance", int(med['Peak_Avoidance'].idxmax() == 1), 1)
    check("ASO lowest self-sufficiency", int(med['Self_Sufficiency'].idxmin() == 1), 1)
    for f in ['Daytime_Shift', 'Peak_Avoidance', 'Load_Factor', 'Coincidence']:
        lo, hi = sorted([med.loc[0, f], med.loc[1, f]])
        check(f"GDP between PE and ASO on {f}", int(lo < med.loc[2, f] < hi), 1)
    cls = rawc['Controlled_Load'].values
    fr = lab == 3
    check("median CLS [FR] ('about a third')", round(float(np.median(cls[fr])), 3), 0.347, 2e-3)
    check("median CLS [other CL users] ('under a fifth')",
          round(float(np.median(cls[(cls > 0) & ~fr])), 3), 0.178, 2e-3)
    check("FR peak avoidance within 0.01 of PE",
          int(abs(med.loc[3, 'Peak_Avoidance'] - med.loc[0, 'Peak_Avoidance']) < 0.01), 1)
    dmed = pd.Series(dom).groupby(lab).median()
    check("GDP weakest memberships", int(dmed.idxmin() == 2), 1)
    check("median dominance [GDP]", round(float(dmed.loc[2]), 3), 0.374, 2e-3)
    movers = lab != lab_fx
    check("fixed-exponent movers: median dominance", round(float(np.median(dom[movers])), 3),
          0.374, 2e-3)
    check("fixed-exponent non-movers: median dominance",
          round(float(np.median(dom[~movers])), 3), 0.433, 2e-3)

    print("\n== ranking (Sec. 3.8, 4.7) ==")
    rank = (-cc).argsort().argsort() + 1
    check("ASO best rank", int(rank[lab == 1].min()), 1)
    check("ASO worst rank", int(rank[lab == 1].max()), 196)
    check("PE best rank", int(rank[lab == 0].min()), 133)
    check("PE worst rank", int(rank[lab == 0].max()), 300)
    cc6 = topsis(X[:, 1:], w[1:] / w[1:].sum(), engaged.max(0)[1:], PROTO[0][1:])[0]
    check("rank correlation with vs without PVY", round(float(spearmanr(cc, cc6)[0]), 3),
          0.998, 1e-3)

    if cap_path.exists():
        print("\n== system size vs features (Sec. 3.2, 4.3) ==")
        kwp = pd.read_csv(cap_path, index_col=0).iloc[:, 0].reindex(cust).values
        kmed = pd.Series(kwp).groupby(lab).median()
        check("PE largest systems", int(kmed.idxmax() == 0), 1)
        check("ASO smallest systems", int(kmed.idxmin() == 1), 1)
        dls, ldf = rawc['Daytime_Shift'].values, rawc['Load_Factor'].values
        for f, lbl, other, want in [('PV_Yield', 'kWp', kwp, 0.09),
                                    ('Self_Sufficiency', 'kWp', kwp, 0.43),
                                    ('Coincidence', 'kWp', kwp, -0.48),
                                    ('Self_Sufficiency', 'DLS', dls, 0.29),
                                    ('Coincidence', 'DLS', dls, 0.42),
                                    ('Coincidence', 'LDF', ldf, 0.44)]:
            check(f"Spearman({f}, {lbl})", round(float(spearmanr(rawc[f].values, other)[0]), 2),
                  want, 0.01)
    else:
        print("\n  SKIP system-size checks: run scripts/02_capacity_check.py first")

    base_path = OUT / 'baselines_comparison.csv'
    if base_path.exists():
        print("\n== comparison with other methods (Table 6) ==")
        got = pd.read_csv(base_path).set_index('method')
        for row in rep['baselines']:
            m_ = row['method']
            for col in ['ARI_vs_wssIFCM', 'stability_subsample', 'pct_dom_lt_0.5',
                        'mean_dominance', 'silhouette_w']:
                check(f"{m_[:18]} {col}", float(got.loc[m_, col]), row[col], 1e-9)
    else:
        print("\n  SKIP Table 6 checks: run scripts/03_baselines.py first")

    print("\n== leave-one-out stability (300 refits) ==")
    flips = np.zeros(len(X), bool)
    per_arch = {a: 0 for a in ARCH}
    unchanged = 0
    total = 0
    for i in range(len(X)):
        keep_i = np.ones(len(X), bool); keep_i[i] = False
        _, _, Ui, _ = fit(X[keep_i], PI[keep_i], W)
        li = Ui.argmax(1)
        same = (li == lab[keep_i])
        unchanged += int(same.sum()); total += len(li)
        moved = np.where(~same)[0]
        for mm in moved:
            gi = np.where(keep_i)[0][mm]
            flips[gi] = True
    check("LOOCV % unchanged", round(unchanged / total * 100, 2),
          rep['loocv_pct_unchanged'], 0.05)
    check("households ever flipped", int(flips.sum()),
          rep['loocv_n_households_ever_flipped'])
    for k, a in enumerate(ARCH):
        per_arch[a] = int((flips & (lab == k)).sum())
        check(f"flips in {a[:3]}", per_arch[a], rep['loocv_flips_by_archetype'][a])

    print("\n" + "=" * 66)
    print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("\nMISMATCHES:")
        for n, g, wv in FAIL:
            print(f"  {n:<44} got={g}  reported={wv}")
    print("=" * 66)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
