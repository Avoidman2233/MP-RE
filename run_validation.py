#!/usr/bin/env python3
"""
Parallel validation: 10 datasets × 5 methods × 1 seed × 1 epoch = 50 tasks
Each task: train 1 epoch + eval base + eval novel → HM.

GPU assignment strategy:
  - Large VRAM datasets (food101, ucf101, sun397, stanford_cars, fgvc_aircraft)
    → GPU0 (4090, 24GB, 5 workers) — less concurrency = less memory pressure
  - Small VRAM datasets → GPU1 (5090, 32GB, 7 workers)
  - Tasks interleaved to avoid clustering large datasets together

Usage: python run_validation.py
"""
import subprocess, os, sys, json, re, time
from multiprocessing import Pool
from collections import defaultdict

DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

# Large VRAM datasets → 4090 (5 workers), Small → 5090 (7 workers)
DS_LARGE = {"food101", "ucf101", "sun397", "stanford_cars", "fgvc_aircraft"}
DS_SMALL = {"caltech101", "oxford_pets", "oxford_flowers", "dtd", "eurosat"}

# Interleaved order: alternate large/small to avoid clustering
DS_ORDER = [
    # large, small, large, small, ...
    "food101", "caltech101",
    "ucf101", "oxford_pets",
    "sun397", "oxford_flowers",
    "stanford_cars", "dtd",
    "fgvc_aircraft", "eurosat",
]

METHODS = {
    "CoOp_MP_RE":       {"cfg": "configs/trainers/CoOp/vit_b16.yaml",                   "nctx": 2},
    "CoCoOp_MP_RE":     {"cfg": "configs/trainers/CoCoOp/vit_b16_c4_ep10_batch1_ctxv1.yaml", "nctx": 2},
    "DePT_MP_RE":       {"cfg": "configs/trainers/DePT/vit_b16_ep20_bs4_lr35.yaml",          "nctx": 2},
    "MaPLe_MP_RE":      {"cfg": "configs/trainers/MaPLe/vit_b16_c2_ep5_batch4_2ctx.yaml",     "nctx": 2},
    "PromptSRC_MP_RE":  {"cfg": "configs/trainers/PromptSRC/vit_b16_c2_ep20_batch4_4+4ctx.yaml","nctx": 2},
}

GPU_CONFIG = {
    0: {"cuda": "0", "workers": 5, "label": "4090-24GB"},
    1: {"cuda": "1", "workers": 7, "label": "5090-32GB"},
}


def assign_gpu(dataset):
    """Large VRAM datasets → GPU0 (5 concurrent), small → GPU1 (7 concurrent)."""
    return 0 if dataset in DS_LARGE else 1


def build_tasks():
    tasks = []
    for ds in DS_ORDER:
        gpu = assign_gpu(ds)
        for method, cfg in METHODS.items():
            out_dir = f"output/validation/{method}/{ds}"
            tasks.append({
                "method": method, "dataset": ds,
                "config_file": cfg["cfg"], "nctx": cfg["nctx"],
                "output_dir": out_dir, "seed": 1,
                "tag": f"{method}/{ds}",
                "gpu": gpu,
            })
    return tasks


def parse_accuracy(text):
    m = re.search(r'\* accuracy:\s+([\d.]+)%', text)
    return float(m.group(1)) if m else None


def run_cmd(cmd, cwd, env, timeout=3600):
    try:
        r = subprocess.run(cmd, shell=True, cwd=cwd, env=env,
                           capture_output=True, text=True, timeout=timeout)
        return parse_accuracy(r.stdout + r.stderr)
    except Exception:
        return None


def worker(task):
    gpu_id = task["gpu"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    method, ds = task["method"], task["dataset"]
    cfg_file = task["config_file"]
    nctx = task["nctx"]
    out_dir = task["output_dir"]
    ds_cfg = f"configs/datasets/{ds}.yaml"

    common = (
        f"--root {DATA} --trainer {method} "
        f"--dataset-config-file {ds_cfg} --config-file {cfg_file} "
        f"--output-dir {out_dir} --seed {task['seed']} "
        f"TRAINER.COOP.N_CTX {nctx} "
        f"TRAINER.MP_RE.USE_PROTOTYPE True TRAINER.MP_RE.N_PROTO 5"
    )
    if method == "MaPLe_MP_RE":
        common += f" TRAINER.MAPLE.N_CTX {nctx}"
    elif method == "PromptSRC_MP_RE":
        common += f" TRAINER.PROMPTSRC.N_CTX_VISION {nctx} TRAINER.PROMPTSRC.N_CTX_TEXT {nctx}"

    # Step 1: Train
    train_acc = run_cmd(f"{PY} train.py {common} OPTIM.MAX_EPOCH 1", PROJ, env, timeout=3600)
    if train_acc is None:
        return {**task, "status": "train_fail", "train_acc": None,
                "base_acc": None, "novel_acc": None, "hm": None}

    # Step 2 & 3: Eval base + novel
    base_acc = run_cmd(
        f"{PY} train.py --eval-only --model-dir {out_dir} --load-epoch 1 {common} DATASET.SUBSAMPLE_CLASSES base",
        PROJ, env, timeout=1800)
    novel_acc = run_cmd(
        f"{PY} train.py --eval-only --model-dir {out_dir} --load-epoch 1 {common} DATASET.SUBSAMPLE_CLASSES new",
        PROJ, env, timeout=1800)

    hm = round(2 * base_acc * novel_acc / (base_acc + novel_acc), 2) if (base_acc and novel_acc) else None

    return {
        **task, "status": "ok",
        "train_acc": round(train_acc, 2) if train_acc else None,
        "base_acc": round(base_acc, 2) if base_acc else None,
        "novel_acc": round(novel_acc, 2) if novel_acc else None,
        "hm": hm,
    }


def schedule(tasks):
    # Split by assigned GPU
    g0 = [t for t in tasks if t["gpu"] == 0]
    g1 = [t for t in tasks if t["gpu"] == 1]
    w0 = GPU_CONFIG[0]["workers"]; w1 = GPU_CONFIG[1]["workers"]

    print(f"GPU0 ({GPU_CONFIG[0]['label']}): {len(g0)} tasks, {w0} workers")
    print(f"GPU1 ({GPU_CONFIG[1]['label']}): {len(g1)} tasks, {w1} workers")
    print(f"  Large datasets → GPU0: {sorted(set(t['dataset'] for t in g0))}")
    print(f"  Small datasets → GPU1: {sorted(set(t['dataset'] for t in g1))}")
    print()

    all_results = []
    with Pool(w0) as p0, Pool(w1) as p1:
        r0 = p0.map_async(worker, g0); r1 = p1.map_async(worker, g1)
        p0.close(); p1.close()

        for i, r in enumerate(r0.get() + r1.get()):
            tag = r["tag"]
            gpu = f"GPU{r['gpu']}"
            if r["status"] == "ok" and r["base_acc"] is not None:
                print(f"[{i+1:2d}/50] {tag:45s} {gpu} base={r['base_acc']:.1f}% novel={r['novel_acc']:.1f}% HM={r['hm']:.1f}")
            else:
                print(f"[{i+1:2d}/50] {tag:45s} {gpu} FAIL [{r['status']}] base={r.get('base_acc')} novel={r.get('novel_acc')}")
            all_results.append(r)
        p0.join(); p1.join()

    return all_results


def print_summary(results):
    print("\n" + "=" * 75)
    print("VALIDATION: 10 datasets × 5 methods × 1 epoch × 1 seed")
    print("=" * 75)

    by_method = defaultdict(list)
    for r in results:
        if r["status"] == "ok" and r["hm"] is not None:
            by_method[r["method"]].append(r["hm"])

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"Completed: {ok}/{len(results)}")
    print(f"\n{'Method':<20s} {'Avg HM':>8s}  Per-dataset HM")
    print("-" * 75)
    for method in METHODS:
        hms = by_method.get(method, [])
        if hms:
            avg = sum(hms) / len(hms)
            details = ", ".join(f"{h:.1f}" for h in hms)
            print(f"{method:<20s} {avg:>7.1f}  [{details}]")
        else:
            print(f"{method:<20s} {'N/A':>7s}  [no results]")

    print(f"\n{'Dataset':<25s}", end="")
    for method in METHODS:
        print(f"{method.split('_')[0]:>7s}", end="")
    print("\n" + "-" * (25 + 7 * len(METHODS)))
    for ds in DS_ORDER:
        print(f"{ds:<25s}", end="")
        for method in METHODS:
            r = [x for x in results if x["dataset"] == ds and x["method"] == method]
            if r and r[0].get("hm") is not None:
                print(f"{r[0]['hm']:>6.1f} ", end="")
            else:
                print(f"{'---':>6s} ", end="")
        print()


def main():
    os.makedirs(os.path.join(PROJ, "output", "validation"), exist_ok=True)
    tasks = build_tasks()
    print(f"Task matrix: {len(tasks)} tasks ({len(DS_ORDER)} ds × {len(METHODS)} methods)")
    results = schedule(tasks)

    out_path = os.path.join(PROJ, "output", "validation", "results.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nSaved: {out_path}")
    print_summary(results)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
