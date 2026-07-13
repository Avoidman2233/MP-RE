#!/usr/bin/env python3
"""
Ray-based parallel validation: StanfordCars × CoOp_MP_RE × 3 seeds.
Replaces multiprocessing.Pool with Ray for automatic GPU scheduling.

Usage: python run_ray_validation.py

Heterogeneous GPU support:
  - GPU 0 (5090, 32GB): capacity=7 concurrent tasks
  - GPU 1 (4090, 24GB): capacity=5 concurrent tasks
  Ray schedules tasks across both GPUs automatically.
"""

import subprocess, os, sys, json, re, time
import ray

DATA  = "/home/lxr/Desktop/LVLM/DATA"
PROJ  = "/home/lxr/Desktop/LVLM/MP-RE"
PY    = "/home/lxr/miniconda3/envs/atprompt/bin/python"

DATASET    = "stanford_cars"
METHOD     = "CoOp_MP_RE"
TRAINER    = "CoOp_MP_RE"
CFG_TRAINER = "CoOp"
CFG_FILE   = "configs/trainers/CoOp/vit_b16.yaml"
DS_CFG     = f"configs/datasets/{DATASET}.yaml"
N_CTX      = 2
EPOCHS     = 100
SHOTS      = 16
SEEDS      = [1, 2, 3]

BASE_MP_RE = ("TRAINER.MP_RE.USE_PROTOTYPE True "
              "TRAINER.MP_RE.N_ASPECTS 4 "
              "TRAINER.MP_RE.N_PROTO 20")
COOP_BASE  = "TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end"


def parse_accuracy(log_path):
    """Extract accuracy from log.txt."""
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        for line in f:
            m = re.search(r'\*\s*accuracy:\s*([\d.]+)%', line)
            if m:
                return float(m.group(1))
    return None


@ray.remote(num_gpus=0.33)   # 3 seeds share 1 GPU's compute
def train_and_eval(seed: int):
    """Train CoOp_MP_RE for one seed, then evaluate base + novel."""
    import os, subprocess, re

    out_dir = f"output/ray_validation/{DATASET}/seed{seed}"
    os.makedirs(os.path.join(PROJ, out_dir), exist_ok=True)

    # ── 1. Train ──
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    label = f"[seed={seed} gpu={gpu_id}]"
    print(f"{label} Starting training ...", flush=True)

    train_cmd = (
        f"{PY} train.py "
        f"--root {DATA} --seed {seed} --trainer {TRAINER} "
        f"--dataset-config-file {DS_CFG} --config-file {CFG_FILE} "
        f"--output-dir {out_dir} "
        f"TRAINER.COOP.N_CTX {N_CTX} "
        f"DATASET.NUM_SHOTS {SHOTS} DATASET.SUBSAMPLE_CLASSES base "
        f"OPTIM.MAX_EPOCH {EPOCHS} "
        f"{COOP_BASE} {BASE_MP_RE}"
    )

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    logf = os.path.join(PROJ, out_dir, "run.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(train_cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=43200)
        if r.returncode != 0:
            with open(logf) as f:
                tail = "".join(f.readlines()[-10:])
            return {"seed": seed, "status": "fail", "error": tail[:300]}
    except subprocess.TimeoutExpired:
        return {"seed": seed, "status": "fail", "error": "timeout"}

    # ── 2. Parse base accuracy ──
    log_path = os.path.join(PROJ, out_dir, "log.txt")
    base_acc = parse_accuracy(log_path)

    # ── 3. Novel-class evaluation ──
    eval_dir = f"output/ray_validation/{DATASET}/seed{seed}_eval"
    os.makedirs(os.path.join(PROJ, eval_dir), exist_ok=True)

    eval_cmd = (
        f"{PY} train.py "
        f"--root {DATA} --seed {seed} --trainer {TRAINER} "
        f"--dataset-config-file {DS_CFG} --config-file {CFG_FILE} "
        f"--output-dir {eval_dir} --model-dir {out_dir} "
        f"--load-epoch {EPOCHS} --eval-only "
        f"TRAINER.COOP.N_CTX {N_CTX} "
        f"DATASET.NUM_SHOTS {SHOTS} DATASET.SUBSAMPLE_CLASSES new "
        f"{COOP_BASE} {BASE_MP_RE}"
    )

    elogf = os.path.join(PROJ, eval_dir, "test_run.log")
    try:
        with open(elogf, "w") as f:
            r = subprocess.run(eval_cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=7200)
    except subprocess.TimeoutExpired:
        return {"seed": seed, "status": "fail", "error": "eval timeout",
                "base_acc": base_acc}

    novel_acc = parse_accuracy(elogf)
    hm = round(2 * base_acc * novel_acc / (base_acc + novel_acc), 2) if base_acc and novel_acc else None

    print(f"{label} DONE base={base_acc:.2f} novel={novel_acc:.2f} HM={hm:.2f}", flush=True)
    return {"seed": seed, "status": "ok", "base_acc": base_acc,
            "novel_acc": novel_acc, "hm": hm}


def main():
    os.makedirs(os.path.join(PROJ, "output", "ray_validation"), exist_ok=True)

    # ── Init Ray ──
    # Detect GPU types via PyTorch (CUDA ordering, not nvidia-smi ordering)
    # CUDA 0 = 4090 (24GB), CUDA 1 = 5090 (32GB)
    gpu_info = []
    try:
        import torch
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpu_info.append({
                "cuda_idx": i,
                "name": p.name,
                "memory_mb": p.total_memory // (1024 * 1024),
            })
    except Exception:
        gpu_info = []

    print(f"GPUs detected (CUDA order):")
    for g in gpu_info:
        mem_gb = g["memory_mb"] / 1024
        cap = max(1, int((mem_gb - 4) / 5))  # 4GB headroom, ~5GB/task
        print(f"  CUDA {g['cuda_idx']}: {g['name']}, {mem_gb:.0f}GB → {cap} concurrent tasks")

    ray.init(num_gpus=len(gpu_info), ignore_reinit_error=True)

    print(f"\nRay cluster: {ray.cluster_resources()}")
    print(f"Launching {len(SEEDS)} tasks on {DATASET} × {METHOD} ...")

    # ── Launch all seeds in parallel ──
    futures = [train_and_eval.remote(seed) for seed in SEEDS]

    # ── Collect results ──
    results = []
    start_time = time.time()
    while len(results) < len(SEEDS):
        done, futures = ray.wait(futures, num_returns=1, timeout=10)
        for ref in done:
            result = ray.get(ref)
            results.append(result)
            s = result["seed"]
            if result["status"] == "ok":
                print(f"  [{len(results)}/{len(SEEDS)}] seed={s} ✓ "
                      f"base={result['base_acc']:.2f} novel={result['novel_acc']:.2f} "
                      f"HM={result['hm']:.2f}", flush=True)
            else:
                print(f"  [{len(results)}/{len(SEEDS)}] seed={s} ✗ {result.get('error','?')[:80]}",
                      flush=True)

    elapsed = time.time() - start_time
    print(f"\nAll tasks completed in {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # ── Summary ──
    ok_results = [r for r in results if r["status"] == "ok"]
    if ok_results:
        bases  = [r["base_acc"] for r in ok_results]
        novels = [r["novel_acc"] for r in ok_results]
        hms    = [r["hm"] for r in ok_results]
        import statistics
        print(f"\n{'='*60}")
        print(f"RESULTS: {DATASET} × {METHOD} × {len(SEEDS)} seeds")
        print(f"  Base:  {statistics.mean(bases):.2f} ± {statistics.stdev(bases):.2f}")
        print(f"  Novel: {statistics.mean(novels):.2f} ± {statistics.stdev(novels):.2f}")
        print(f"  HM:    {statistics.mean(hms):.2f} ± {statistics.stdev(hms):.2f}")
        print(f"{'='*60}")

    # Save results
    out_path = os.path.join(PROJ, "output", "ray_validation", "results.json")
    json.dump({"dataset": DATASET, "method": METHOD, "seeds": SEEDS,
               "results": results, "elapsed_s": elapsed}, open(out_path, "w"), indent=2)
    print(f"\nResults saved to {out_path}")

    ray.shutdown()


if __name__ == "__main__":
    main()
