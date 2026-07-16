#!/usr/bin/env python3
"""Archive experiment results from pipeline output to ./saves/.

Reads output/results_mp_re.json, copies relevant logs, and creates
a structured experiment archive under ./saves/<name>_<timestamp>/.

Directory structure:
    saves/<name>_<timestamp>/
        summary.json
        results/<method>/<dataset>.json    # 3 seeds: base/novel/hm
        logs/<method>/<dataset>/seed<N>.log

Usage:
    python scripts/save_experiment.py                          # auto-name
    python scripts/save_experiment.py --name deepseek_v1       # custom name
    python scripts/save_experiment.py --source output/results_mp_re.json
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parent.parent


def git_commit_and_hash(exp_name):
    """Auto-commit current state and return commit hash for reproducibility."""
    try:
        # Stage all changes
        subprocess.run(["git", "add", "-A"], cwd=PROJ_ROOT, capture_output=True)
        # Check if there's anything to commit
        r = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=PROJ_ROOT)
        if r.returncode != 0:
            subprocess.run(
                ["git", "commit", "-m", f"experiment: {exp_name}"],
                cwd=PROJ_ROOT, capture_output=True,
            )
        # Get current commit hash
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJ_ROOT, capture_output=True, text=True,
        )
        return r.stdout.strip()
    except Exception as e:
        print(f"WARNING: git commit failed: {e}")
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser(description="Archive pipeline experiment results")
    p.add_argument("--name", type=str, default=None,
                   help="Experiment name (default: auto-generated from results)")
    p.add_argument("--source", type=str, default="output/results_mp_re.json",
                   help="Path to pipeline results JSON")
    p.add_argument("--output", type=str, default="saves",
                   help="Root directory for experiment archives")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be done without doing it")
    return p.parse_args()


def load_results(source_path):
    path = PROJ_ROOT / source_path
    if not path.exists():
        print(f"ERROR: Results file not found: {path}")
        sys.exit(1)
    with open(path) as f:
        data = json.load(f)
    # Support both old flat-list and new structured format
    if isinstance(data, list):
        tasks = data
    elif isinstance(data, dict) and "tasks" in data:
        tasks = data["tasks"]
    else:
        print(f"ERROR: Unexpected results format")
        sys.exit(1)
    return tasks, datetime.fromtimestamp(os.path.getmtime(path))


def group_by_method_dataset(results):
    groups = {}
    stats = {"total": len(results), "ok": 0, "failed": 0}
    for r in results:
        key = (r["method"], r["dataset"])
        if key not in groups:
            groups[key] = []
        groups[key].append(r)
        if r.get("status") == "ok" and r.get("hm") is not None:
            stats["ok"] += 1
        else:
            stats["failed"] += 1
    return groups, stats


def build_dataset_json(entries):
    seeds = []
    best_hm = -1
    best_seed = None
    hm_values = []
    for e in sorted(entries, key=lambda x: x["seed"]):
        seed_data = {
            "seed": e["seed"],
            "base_acc": e.get("base_acc"),
            "novel_acc": e.get("novel_acc"),
            "hm": e.get("hm"),
        }
        seeds.append(seed_data)
        if e.get("hm") is not None:
            hm_values.append(e["hm"])
            if e["hm"] > best_hm:
                best_hm = e["hm"]
                best_seed = e["seed"]

    return {
        "method": entries[0]["method"],
        "dataset": entries[0]["dataset"],
        "seeds": seeds,
        "best_seed": best_seed,
        "best_hm": round(best_hm, 2) if best_hm is not None else None,
        "avg_hm": round(sum(hm_values) / len(hm_values), 2) if hm_values else None,
    }


def find_log_path(dataset, method, seed):
    """Locate the training run.log for a given task."""
    base = PROJ_ROOT / "output" / dataset / method
    if not base.exists():
        return None
    for cfg_dir in sorted(base.iterdir(), reverse=True):
        if not cfg_dir.is_dir():
            continue
        for nctx_dir in sorted(cfg_dir.iterdir(), reverse=True):
            if not nctx_dir.is_dir() or not nctx_dir.name.startswith("nctx"):
                continue
            for ep_dir in sorted(nctx_dir.iterdir(), reverse=True):
                if not ep_dir.is_dir() or not ep_dir.name.startswith("CTX"):
                    continue
                run_log = ep_dir / f"seed{seed}" / "run.log"
                if run_log.exists():
                    return str(run_log)
    return None


def compute_method_avg(groups):
    method_hms = defaultdict(list)
    for (method, _), entries in groups.items():
        for e in entries:
            if e.get("hm") is not None:
                method_hms[method].append(e["hm"])
    return {m: round(sum(v) / len(v), 2) for m, v in method_hms.items()}


def save_experiment(results, source_mtime, name, saves_root, dry_run=False):
    groups, stats = group_by_method_dataset(results)
    methods = sorted(set(m for m, _ in groups))
    datasets = sorted(set(d for _, d in groups))

    if name is None:
        name = "experiment"
    timestamp = source_mtime.strftime("%Y-%m-%d_%H%M")
    exp_name = f"{name}_{timestamp}"
    exp_dir = PROJ_ROOT / saves_root / exp_name

    # Auto-commit and record git version for reproducibility
    git_hash = git_commit_and_hash(exp_name)

    print(f"Experiment: {exp_name}")
    print(f"Git commit: {git_hash}")
    print(f"Source: output/results_mp_re.json ({source_mtime.strftime('%Y-%m-%d %H:%M')})")
    print(f"Tasks: {stats['total']} total, {stats['ok']} ok, {stats['failed']} failed")
    print()

    if dry_run:
        print("[DRY RUN] Would create:", exp_dir)
        for (method, ds), entries in sorted(groups.items()):
            print(f"  results/{method}/{ds}.json ({len(entries)} seeds)")
        return exp_dir

    results_root = exp_dir / "results"
    logs_root = exp_dir / "logs"
    for method in methods:
        (results_root / method).mkdir(parents=True, exist_ok=True)
        for ds in datasets:
            (logs_root / method / ds).mkdir(parents=True, exist_ok=True)

    log_copied, log_missed = 0, 0
    for (method, ds), entries in sorted(groups.items()):
        ds_json = build_dataset_json(entries)
        result_path = results_root / method / f"{ds}.json"
        with open(result_path, "w") as f:
            json.dump(ds_json, f, indent=2, ensure_ascii=False)

        for e in entries:
            seed = e["seed"]
            log_src = find_log_path(ds, method, seed)
            log_dst = logs_root / method / ds / f"seed{seed}.log"
            if log_src:
                shutil.copy2(log_src, log_dst)
                log_copied += 1
            else:
                with open(log_dst, "w") as f:
                    f.write(f"# Log not found for {method}/{ds}/seed{seed}\n")
                log_missed += 1

    method_avg = compute_method_avg(groups)
    all_hms = [e["hm"] for es in groups.values() for e in es if e.get("hm") is not None]
    summary = {
        "experiment_name": name,
        "git_commit": git_hash,
        "pipeline_end": source_mtime.strftime("%Y-%m-%d %H:%M"),
        "source": "output/results_mp_re.json",
        "methods": methods,
        "datasets": datasets,
        "per_method_avg_hm": method_avg,
        "overall_avg_hm": round(sum(all_hms) / len(all_hms), 2) if all_hms else None,
        "total_tasks": stats["total"],
        "ok": stats["ok"],
        "failed": stats["failed"],
    }
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Results: {results_root}/")
    print(f"Logs:    {logs_root}/ ({log_copied} copied, {log_missed} missed)")
    print(f"Summary: {exp_dir / 'summary.json'}")
    print(f"\nOverall Avg HM: {summary['overall_avg_hm']}")
    for m, avg in method_avg.items():
        print(f"  {m}: {avg}")

    return exp_dir


def main():
    args = parse_args()
    results, source_mtime = load_results(args.source)
    save_experiment(results, source_mtime, args.name, args.output, args.dry_run)


if __name__ == "__main__":
    main()
