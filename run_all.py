"""Run the scripts in order and report the result of each."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'scripts'
LOGS = ROOT / 'logs'
sys.path.insert(0, str(SCRIPTS))

STAGES = [
    ("Stage 1 - main analysis",
     "reads the raw yearly files; every later step uses its outputs",
     ["01_pipeline.py"]),
    ("Stage 2 - derived results",
     "need Stage 1",
     ["02_capacity_check.py", "03_baselines.py"]),
    ("Stage 3 - figures and robustness tests",
     "need Stage 1; 07 and 08 also read the raw files",
     ["04_fig_hesitation.py", "05_figures.py", "06_fig_baselines_scatter.py",
      "07_missing_data_test.py", "08_faulty_days_check.py"]),
    ("Stage 4 - checks",
     "run last so the checks see every output",
     ["09_verify_results.py", "10_formulation_checks.py"]),
]

HIGHLIGHT = {
    "01_pipeline.py": ("Cluster sizes",),
    "02_capacity_check.py": ("chi2 =", "PE in top quartile"),
    "08_faulty_days_check.py": ("clean (none)", "[drop all flagged days]"),
    "09_verify_results.py": ("RESULT:",),
    "10_formulation_checks.py": ("RESULT:",),
}


def preflight():
    problems = []
    from common import yearly_csvs, data_dir
    try:
        yearly_csvs()
    except SystemExit as e:
        problems.append(str(e))
    for s in [x for _, _, group in STAGES for x in group]:
        if not (SCRIPTS / s).is_file():
            problems.append(f"missing script: scripts/{s}")
    return problems, data_dir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', help='folder holding the raw Ausgrid files '
                                       '(default: data/raw, or AUSGRID_DATA_DIR)')
    ap.add_argument('--list', action='store_true', help='print the plan, run nothing')
    ap.add_argument('--keep-going', action='store_true', help='do not stop on failure')
    ap.add_argument('--skip-verify', action='store_true', help='omit Stage 4')
    args = ap.parse_args()

    if args.data_dir:
        os.environ['AUSGRID_DATA_DIR'] = str(Path(args.data_dir).resolve())
    stages = STAGES[:-1] if args.skip_verify else STAGES

    if args.list:
        print("Rebuild plan\n")
        n = 0
        for title, why, group in stages:
            print(f"{title}  ({why})")
            for s in group:
                n += 1
                print(f"    {n}. scripts/{s}")
            print()
        return 0

    problems, ddir = preflight()
    if problems:
        print("Cannot start:")
        for p in problems:
            print("  " + p.replace('\n', '\n  '))
        return 2

    LOGS.mkdir(exist_ok=True)
    results, failed = [], []
    t_start = time.time()
    print(f"Python {sys.version.split()[0]}")
    print(f"Raw data: {ddir}")
    print("Logs: logs/\n")

    for title, _why, group in stages:
        print(f"--- {title}")
        for script in group:
            t0 = time.time()
            proc = subprocess.run([sys.executable, str(SCRIPTS / script)], cwd=ROOT,
                                  capture_output=True, text=True,
                                  encoding='utf-8', errors='replace')
            dt = time.time() - t0
            log = LOGS / (Path(script).stem + '.log')
            log.write_text((proc.stdout or '') + "\n--- STDERR ---\n" + (proc.stderr or ''),
                           encoding='utf-8')
            ok = proc.returncode == 0
            results.append((script, ok, dt, proc.stdout or ''))
            print(f"  [{'OK ' if ok else 'FAIL'}] {script:<30} {dt:6.1f}s")
            if not ok:
                failed.append(script)
                tail = [l for l in ((proc.stderr or '') + (proc.stdout or '')).strip().split('\n')
                        if l.strip()]
                for line in tail[-4:]:
                    print(f"         {line}")
                if not args.keep_going:
                    print(f"\nStopped at {script}. Full output: logs/{log.name}")
                    return 1
        print()

    print("=" * 66)
    for script, keys in HIGHLIGHT.items():
        out = next((o for s, ok, _, o in results if s == script and ok), None)
        if not out:
            continue
        for line in out.split('\n'):
            if any(k in line for k in keys):
                print("  " + line.strip())
    print("=" * 66)
    print(f"{len(results) - len(failed)}/{len(results)} steps succeeded "
          f"in {time.time() - t_start:.0f}s")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
