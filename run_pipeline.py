"""FlowCast one-command pipeline runner.

Runs the existing project scripts in dependency order, logs every run to
logs/, stops at the first failure, and prints a summary.

Usage:
    python run_pipeline.py --list
    python run_pipeline.py --dry-run
    python run_pipeline.py --stages data,classical --allow-overwrite
    python run_pipeline.py --allow-overwrite            # everything

SAFETY: these scripts WRITE into data/ and outputs/ and will overwrite
existing results. Run them in a COPY of the project folder (without .venv),
never in the folder that holds your frozen results.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

STAGES: dict[str, list[str]] = {
    # raw data -> cleaned -> merged -> features -> chronological splits
    "data": [
        "src/data/profile_data.py",
        "src/data/quality_checks.py",
        "src/data/validate_traffic.py",
        "src/data/clean_data.py",
        "src/data/clean_weather.py",
        "src/data/clean_calendar.py",
        "src/data/merge_datasets.py",
        "src/data/feature_engineering.py",
        "src/analysis/eda.py",
        "src/analysis/prepare_data.py",
        "src/analysis/validate_preparation.py",
    ],
    # baselines, classical models, volume test evaluation
    "classical": [
        "src/analysis/persistence_baseline.py",
        "src/analysis/classical_models.py",
        "src/analysis/tune_random_forest.py",
        "src/analysis/tune_random_forest_extended.py",
        "src/analysis/advanced_models.py",
        "src/analysis/final_test_evaluation.py",
        "src/analysis/linear_regression_from_scratch_01.py",
        "src/analysis/svm_baseline_01.py",
    ],
    # LSTM/GRU, tuning, frozen ensemble, extended GRU search + one-shot test
    "sequence": [
        "src/analysis/train_sequence_models.py",
        "src/analysis/compare_sequence_vs_classical.py",
        "src/analysis/tune_sequence_models.py",
        "src/analysis/final_test_sequence_comparison.py",
        "src/analysis/validation_gru_ensemble.py",
        "src/analysis/final_test_ensemble_comparison.py",
        "src/analysis/gru_extended_search_01.py",
        "src/analysis/final_test_gru_extended.py",
    ],
    # congestion model with corridor features + one-shot test
    "congestion": [
        "src/analysis/catboost_final_congestion_attempt.py",
        "src/analysis/congestion_corridor_final_test_01.py",
    ],
    # accident-risk candidate + one-shot test
    "accident": [
        "src/analysis/accident_risk_competition.py",
        "src/analysis/finalize_accident_risk.py",
        "src/analysis/final_test_accident_risk.py",
    ],
}
ORDER = ["data", "classical", "sequence", "congestion", "accident"]


def build_plan(selected: list[str]) -> list[tuple[str, Path]]:
    return [(s, ROOT / rel) for s in ORDER if s in selected for rel in STAGES[s]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(ORDER),
                    help=f"comma list from: {', '.join(ORDER)} (default: all)")
    ap.add_argument("--list", action="store_true", help="list the plan and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="check that every script exists, run nothing")
    ap.add_argument("--allow-overwrite", action="store_true",
                    help="required to actually run (scripts overwrite results)")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a failing script")
    args = ap.parse_args()

    selected = [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in selected if s not in STAGES]
    if bad:
        print(f"Unknown stage(s): {bad}. Choose from {ORDER}")
        return 2
    plan = build_plan(selected)

    missing = [str(p.relative_to(ROOT)) for _, p in plan if not p.exists()]
    for i, (stage, p) in enumerate(plan, 1):
        flag = "" if p.exists() else "   <-- MISSING"
        print(f"{i:2d}. [{stage:10s}] {p.relative_to(ROOT)}{flag}")
    if args.list:
        return 0
    if missing:
        print(f"\n{len(missing)} script(s) missing: {missing}")
        return 2
    if args.dry_run:
        print("\nDry run OK: every script exists. Nothing was run.")
        return 0
    if not args.allow_overwrite:
        print("\nREFUSING TO RUN: these scripts overwrite data/ and outputs/.\n"
              "Run in a COPY of the project, then add --allow-overwrite.")
        return 2

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"pipeline_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    results = []
    with log_path.open("w", encoding="utf-8") as log:
        for i, (stage, script) in enumerate(plan, 1):
            header = f"\n===== [{i}/{len(plan)}] {stage}: {script.relative_to(ROOT)} ====="
            print(header)
            log.write(header + "\n")
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, str(script)], cwd=ROOT, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:           # stream to console and log
                print(line, end="")
                log.write(line)
            code = proc.wait()
            secs = time.time() - t0
            results.append((script.relative_to(ROOT), code, secs))
            log.write(f"\n[exit code {code}, {secs:.0f}s]\n")
            if code != 0 and not args.keep_going:
                print(f"\nSTOPPED: {script.name} failed (exit {code}). See {log_path}")
                break

    print("\n===== SUMMARY =====")
    for rel, code, secs in results:
        print(f"{'OK  ' if code == 0 else 'FAIL'} {secs:7.0f}s  {rel}")
    print(f"Log: {log_path}")
    return 0 if all(c == 0 for _, c, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
