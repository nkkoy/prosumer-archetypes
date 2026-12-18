"""Cross-tabulate the archetypes against installed PV capacity quartiles."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (OUT, FEATURES, ARCH, SAATY, PROTO, ALPHA, M, REPORTED_SIZES,
                    yearly_csvs, read_ifs, rel)
from wssifcm_core import wss_ifcm, ahp_weights


def capacity_from_raw(path=None):
    frames = []
    for _, f in yearly_csvs(path):
        df = pd.read_csv(f, skiprows=1, usecols=['Customer', 'Generator Capacity'])
        frames.append(df.drop_duplicates('Customer'))
        print(f"  read {f.name}: {df['Customer'].nunique()} customers")
    cap = (pd.concat(frames).drop_duplicates('Customer')
             .set_index('Customer')['Generator Capacity'].sort_index())
    multi = pd.concat(frames).groupby('Customer')['Generator Capacity'].nunique()
    if (multi > 1).any():
        print(f"  WARNING: {(multi > 1).sum()} customers report >1 capacity across years")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=None,
                    help='folder holding the raw Ausgrid yearly CSVs')
    ap.add_argument('--capacity-csv', help='pre-extracted per-customer capacity CSV')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    cap_out = OUT / 'capacity_per_customer.csv'
    if args.capacity_csv:
        cap = pd.read_csv(args.capacity_csv, index_col=0).iloc[:, 0]
    else:
        print("Extracting installed capacity from the raw Ausgrid files:")
        cap = capacity_from_raw(args.data_dir)
        cap.to_csv(cap_out)
        print(f"  wrote {rel(cap_out)}")

    print(f"\ncapacity: n={len(cap)}  median={cap.median()} kWp  "
          f"max={cap.max()} kWp   (Ausgrid notes: median 1.50, mean 1.68)")

    ifs = read_ifs()
    X, PI = ifs['mu'][FEATURES].values, ifs['pi'][FEATURES].values
    cust = ifs.index.astype(int)
    w = ahp_weights(SAATY)[0]
    _, _, Us, _ = wss_ifcm(X, PROTO, PI, np.ones(len(X)), np.diag(w),
                           archetype_names=ARCH, c=4, m=M, alpha=ALPHA,
                           exact_ao=True)
    lab = Us.argmax(1)
    sizes = [int((lab == k).sum()) for k in range(4)]
    assert sizes == REPORTED_SIZES, f"partition differs from the reported one: {sizes}"
    print(f"reported partition confirmed {sizes}")

    cap = cap.reindex(cust)
    assert cap.notna().all(), "capacity missing for some clustered households"

    # pd.qcut keeps tied capacities in the same quartile, so the bins are unequal (83/104/48/65).
    q = pd.qcut(cap, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    edges = pd.qcut(cap, 4, retbins=True)[1]
    print("quartile edges (kWp):", [round(float(e), 2) for e in edges])

    ct = pd.crosstab(pd.Series([ARCH[i] for i in lab], index=cust, name='Archetype'),
                     q).reindex(ARCH)
    print("\ncounts:\n" + ct.to_string())
    print("\nrow shares (%):\n" + (ct.div(ct.sum(1), axis=0) * 100).round(1).to_string())

    chi2, p, dof, _ = chi2_contingency(ct)
    V = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    print(f"\nchi2 = {chi2:.2f}   dof = {dof}   p = {p:.4f}   Cramer's V = {V:.3f}")
    print("median kWp by archetype: " +
          ", ".join(f"{ARCH[k][:3]} {cap[lab == k].median():.3f}" for k in range(4)))
    pe = ct.loc['Passive Exporter']
    aso = ct.loc['Active Self-Optimizer']
    print(f"PE in top quartile: {pe['Q4'] / pe.sum() * 100:.1f}%   "
          f"ASO in lower two: {aso[['Q1', 'Q2']].sum() / aso.sum() * 100:.1f}%")

    out = OUT / 'capacity_crosstab.csv'
    ct.to_csv(out)
    print(f"\nwrote {rel(out)}")


if __name__ == '__main__':
    main()
