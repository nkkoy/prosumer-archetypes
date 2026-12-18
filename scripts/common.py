"""Shared settings and data loading for the numbered scripts."""

import hashlib
import os
import re
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings('ignore', message='KMeans is known to have a memory leak')

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'
DEFAULT_DATA_DIR = ROOT / 'data' / 'raw'

FEATURES = ['PV_Yield', 'Self_Sufficiency', 'Coincidence', 'Daytime_Shift',
            'Load_Factor', 'Peak_Avoidance', 'Controlled_Load']
SHORT = ['PVY', 'SSR', 'CCR', 'DLS', 'LDF', 'PKA', 'CLS']
ARCH = ['Passive Exporter', 'Active Self-Optimizer',
        'Grid-Dependent Prosumer', 'Flexible Responder']
ASHORT = ['PE', 'ASO', 'GDP', 'FR']

SAATY = np.array([
    [1, 1, 1/3, 1/6, 1/3, 1/5, 1/2],
    [1, 1, 1/2, 1/5, 1/3, 1/4, 1/2],
    [3, 2, 1,   1/2, 1,   1/2, 1],
    [6, 5, 2,   1,   2,   1,   3],
    [3, 3, 1,   1/2, 1,   1/2, 2],
    [5, 4, 2,   1,   2,   1,   3],
    [2, 2, 1,   1/3, 1/2, 1/3, 1],
], dtype=float)

PROTO = np.array([
    [0.45, 0.20, 0.20, 0.20, 0.30, 0.25, 0.10],
    [0.80, 0.80, 0.85, 0.85, 0.75, 0.75, 0.70],
    [0.55, 0.25, 0.40, 0.30, 0.35, 0.20, 0.25],
    [0.60, 0.55, 0.55, 0.55, 0.60, 0.80, 0.85],
])

ALPHA = 0.3  # selected by the two-stage rule in 01_pipeline.py
M = 2.0
PI_MAX = 0.25
MIN_DAYS = 30
SOLAR_IDX = list(range(18, 30))    # 09:00-15:00
EVENING_IDX = list(range(34, 42))  # 17:00-21:00
REPORTED_SIZES = [78, 87, 63, 72]

# cheksum to verify if same data used to replicate
KNOWN_SHA256 = {
    '2010-2011': '2fc1f615e22fbd8ec350cdb19f7465d3a038453fc2ffd19473ef1bd38fd28289',
    '2011-2012': 'a7d6abd1369311a5566e00d249141fd8aec28e9faba0bc928788607d961fc8c8',
    '2012-2013': 'e4be46b3c9991c65735a9545319a2f1c33be8e639c75a17a88e0323a8e5098be',
}
META_COLS = ['Customer', 'Generator Capacity', 'Postcode', 'Consumption Category', 'date']


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def data_dir(path=None):
    if path:
        return Path(path)
    env = os.environ.get('AUSGRID_DATA_DIR')
    return Path(env) if env else DEFAULT_DATA_DIR


def yearly_csvs(path=None):
    root = data_dir(path)
    span_re = re.compile(r'(20\d{2})\s*[-\u2013_]\s*(20\d{2})')
    found = {}
    for f in sorted(root.rglob('*.csv')):
        hit = span_re.search(f.name)
        if not hit:
            continue
        cols = pd.read_csv(f, skiprows=1, nrows=0).columns
        if not {'Customer', 'Consumption Category', 'Generator Capacity'} <= set(cols):
            continue
        span = f"{hit.group(1)}-{hit.group(2)}"
        if span in found:
            raise SystemExit(f"Two files for {span} below {root}:\n  {found[span]}\n  {f}\n"
                             "Keep one copy of each yearly file.")
        found[span] = f
    expected = sorted(KNOWN_SHA256)
    if sorted(found) != expected:
        hint = ''
        if not found and any(root.rglob('*.zip')):
            hint = '\nThe folder holds .zip files. Unzip them first.'
        raise SystemExit(f"Expected the yearly files {expected} below {root}, "
                         f"found {sorted(found) or 'none'}.{hint}\n"
                         "See data/raw/README.md for how to obtain the data.")
    return [(s, found[s]) for s in expected]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def read_raw(path=None, verbose=False, check_hash=False):
    frames = []
    for span, f in yearly_csvs(path):
        if check_hash:
            ok = sha256(f) == KNOWN_SHA256[span]
            print(f"  {f.name}: SHA-256 {'matches the archive copy' if ok else 'DIFFERS from the archive copy'}")
        df = pd.read_csv(f, skiprows=1)  # line 1 is a provider notice
        df.columns = [str(c).strip() for c in df.columns]
        frames.append(df)
        if verbose:
            print(f"  {f.name}: {df.shape[0]:,} rows x {df.shape[1]} cols")
    raw = pd.concat(frames, ignore_index=True)
    time_cols = [c for c in raw.columns
                 if c not in META_COLS and not str(c).lower().startswith('unnamed')][:48]
    # The first year writes dates as 1-Jul-10, the later years as 1/07/2011.
    d1 = pd.to_datetime(raw['date'], format='%d-%b-%y', errors='coerce')
    d2 = pd.to_datetime(raw['date'], format='%d/%m/%Y', errors='coerce')
    raw['date'] = d1.fillna(d2)
    for c in time_cols:
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
    raw['Consumption Category'] = raw['Consumption Category'].astype(str).str.strip().str.upper()
    return raw, time_cols


Days = namedtuple('Days', 'raw time_cols capacity GC GG CL index gc gg valid')


def load_days(path=None, verbose=False, check_hash=False):
    raw, time_cols = read_raw(path, verbose=verbose, check_hash=check_hash)
    capacity = raw.groupby('Customer')['Generator Capacity'].first()

    def channel(cat):
        sub = raw[raw['Consumption Category'] == cat]
        return sub.groupby(['Customer', 'date'])[time_cols].sum(min_count=1)

    GC, GG, CL = channel('GC'), channel('GG'), channel('CL')
    index = GC.index.intersection(GG.index)
    gc, gg = GC.loc[index].values, GG.loc[index].values
    valid = (~np.isnan(gc).any(axis=1)) & (~np.isnan(gg).any(axis=1))
    return Days(raw, time_cols, capacity, GC, GG, CL, index, gc, gg, valid)


def daily_features(days):
    gc, gg = days.gc, days.gg
    C = np.nansum(gc, axis=1)
    G = np.nansum(gg, axis=1)
    O = np.nansum(np.minimum(gc, gg), axis=1)
    Pk = np.nanmax(np.where(np.isnan(gc), 0, gc), axis=1)
    S = np.nansum(gc[:, SOLAR_IDX], axis=1)
    E = np.nansum(gc[:, EVENING_IDX], axis=1)
    L = days.CL.reindex(days.index).fillna(0.0).values.sum(axis=1)
    cap = days.capacity.reindex(days.index.get_level_values('Customer')).values
    with np.errstate(divide='ignore', invalid='ignore'):
        return pd.DataFrame({
            'PV_Yield':         np.where(cap > 0, G / cap, np.nan),
            'Self_Sufficiency': np.where(C > 0, O / C, np.nan),
            'Coincidence':      np.where(G > 0, O / G, np.nan),
            'Daytime_Shift':    np.where(C > 0, S / C, np.nan),
            'Load_Factor':      np.where(Pk > 0, (C / len(days.time_cols)) / Pk, np.nan),
            'Peak_Avoidance':   np.where(C > 0, 1.0 - E / C, np.nan),
            'Controlled_Load':  np.where((C + L) > 0, L / (C + L), np.nan),
        }, index=days.index)


def minmax(a, hi=1.0):
    lo, up = a.min(axis=0), a.max(axis=0)
    return hi * (a - lo) / np.where(up - lo > 0, up - lo, 1.0)


def build_ifs(day_arrays, hesitation=True):
    n_h = len(day_arrays)
    med = np.array([np.nanmedian(a, axis=0) for a in day_arrays])
    q1 = np.array([np.nanpercentile(a, 25, axis=0) for a in day_arrays])
    q3 = np.array([np.nanpercentile(a, 75, axis=0) for a in day_arrays])
    n = np.array([len(a) for a in day_arrays], float)
    mu = minmax(med)
    if not hesitation:
        return mu, np.zeros_like(mu)
    disp = (q3 - q1) / (np.abs(med) + 1e-9)
    vol = np.column_stack([rankdata(disp[:, j]) / n_h for j in range(disp.shape[1])])
    gap = rankdata(1.0 - n / n.max()) / n_h
    pi = minmax(0.7 * vol + 0.3 * gap[:, None], PI_MAX)
    tot = mu + pi
    over = tot > 1
    mu[over] /= tot[over]
    pi[over] /= tot[over]
    return mu, pi


def read_ifs():
    f = OUT / 'household_ifs.csv'
    if not f.exists():
        raise SystemExit(f"{rel(f)} not found. Run scripts/01_pipeline.py first.")
    return pd.read_csv(f, header=[0, 1], index_col=0)
