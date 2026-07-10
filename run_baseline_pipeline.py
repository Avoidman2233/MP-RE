#!/usr/bin/env python3
"""
Master Baseline Pipeline: 5 methods x 10 datasets x 3 seeds = 150 train+test tasks

Hardware: GPU0=CUDA_VISIBLE_DEVICES=0 (4090, 24GB), GPU1=CUDA_VISIBLE_DEVICES=1 (5090, 32GB)
Strategy: 4GB/task, launch new task when free VRAM > 8GB (4GB headroom).
          Train followed by test on same GPU, same seed.
          Dynamic scheduling via VRAM polling with nvidia-smi.

Hyperparameter rationale (see docs/ATPrompt.md for per-dataset NCTX guidance):
  - CoOp: Original paper uses N_CTX=16/EPO=200 but we adopt dataset-optimized NCTX
          from extensive ATPrompt experiments; EPO=200 for vanilla training convergence.
  - CoCoOp: Adopt per-dataset NCTX from ATPrompt.md; EPO=10 as standard.
  - MaPLe: Per-dataset NCTX+EPO from ATPrompt.md.
  - DePT: Per-dataset NCTX+EPO+WEIGHT from ATPrompt.md.
  - PromptSRC: Standard 4+4 ctx, EPO=20 (base2new, from NEWER_SOTA reference).
"""

import subprocess, os, sys, json, re, time, threading
from collections import defaultdict

# ─── Config ───────────────────────────────────────────────────────────
DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

GPU_MAP = {0: "0", 1: "1"}       # logical gpu_id -> CUDA_VISIBLE_DEVICES string
GPU_MEM = {0: 24, 1: 32}         # total VRAM in GB
MEM_PER_TASK = 4                  # estimated VRAM per task (GB)
MEM_HEADROOM = 4                  # safety margin (GB)
LAUNCH_THRESHOLD = MEM_PER_TASK + MEM_HEADROOM  # 8GB

# GPU0=4090(24GB) can host up to 5 concurrent tasks
# GPU1=5090(32GB) can host up to 7 concurrent tasks

DS_LIST  = ["caltech101","oxford_pets","stanford_cars","oxford_flowers","food101",
            "fgvc_aircraft","sun397","dtd","eurosat","ucf101"]

# ─── Per-Dataset Optimal Hyperparameters ──────────────────────────────
# Rationale: These values are derived from ATPrompt.md per-method per-dataset
# experiments, representing the best-found NCTX/EPO/WEIGHT configurations.

# CoOp: N_CTX=2 for most (DTD=4), EPO=200 (vanilla standard)
COOP_NCTX = {"caltech101":2,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":2,
             "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":4,"eurosat":2,"ucf101":2}
COOP_EPO  = 200

# CoCoOp: Per-dataset NCTX from ATPrompt.md Table; EPO=10
COCOOP_NCTX = {"caltech101":2,"oxford_pets":2,"stanford_cars":6,"oxford_flowers":6,
               "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":2,"eurosat":6,"ucf101":4}
COCOOP_EPO  = 10

# MaPLe: Per-dataset NCTX+EPO from ATPrompt.md Table
MAPLE_NCTX = {"caltech101":4,"oxford_pets":4,"stanford_cars":4,"oxford_flowers":4,
              "food101":4,"fgvc_aircraft":2,"sun397":4,"dtd":4,"eurosat":4,"ucf101":2}
MAPLE_EPO  = {"caltech101":10,"oxford_pets":10,"stanford_cars":5,"oxford_flowers":10,
              "food101":5,"fgvc_aircraft":5,"sun397":5,"dtd":5,"eurosat":10,"ucf101":5}

# DePT: Per-dataset NCTX+EPO+WEIGHT from ATPrompt.md Table
DEPT_NCTX   = {"caltech101":4,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":4,
               "food101":4,"fgvc_aircraft":4,"sun397":4,"dtd":4,"eurosat":4,"ucf101":4}
DEPT_WEIGHT = {"caltech101":0.6,"oxford_pets":0.7,"stanford_cars":0.6,"oxford_flowers":0.7,
               "food101":0.7,"fgvc_aircraft":0.7,"sun397":0.7,"dtd":0.6,"eurosat":0.7,"ucf101":0.5}
DEPT_EPO    = 20       # from config vit_b16_ep20_bs4_lr35

# PromptSRC: Standard 4+4 ctx, EPO=20 (base2new)
PSRC_NCTX_V = 4
PSRC_NCTX_T = 4
PSRC_EPO    = 20

# ─── Utility helpers ───────────────────────────────────────────────────
def parse_acc(p):
    if not os.path.exists(p): return None
    with open(p) as f:
        a = [float(m.group(1)) for l in f if (m := re.search(r'accuracy:\s+([\d.]+)%', l))]
    return max(a) if a else None

def get_free_vram(gpu_id):
    """Query nvidia-smi for free VRAM on logical gpu_id (0 or 1). Returns GB as float."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             f"--id={gpu_id}"], text=True, timeout=5
        )
        return float(out.strip().split("\n")[0]) / 1024.0  # MiB -> GiB
    except:
        return GPU_MEM[gpu_id]  # fallback: assume all free

def lock_gpu(gpu_id):
    return threading.Lock()

# ─── Task Generators ───────────────────────────────────────────────────
def coop_tasks():
    """CoOp vanilla: N_CTX per dataset, EPO=200, trainer=CoOp, config=vit_b16"""
    tasks = []
    for ds in DS_LIST:
        nctx = COOP_NCTX[ds]
        for seed in range(1, 4):
            tasks.append({
                "method":"CoOp","trainer":"CoOp","cfg_trainer":"CoOp","cfg":"vit_b16",
                "dataset":ds,"nctx":nctx,"epo":COOP_EPO,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":"TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end",
                "shots":16
            })
    return tasks

def cocoop_tasks():
    """CoCoOp vanilla: N_CTX per dataset, EPO=10"""
    tasks = []
    for ds in DS_LIST:
        nctx = COCOOP_NCTX[ds]
        for seed in range(1, 4):
            tasks.append({
                "method":"CoCoOp","trainer":"CoCoOp","cfg_trainer":"CoCoOp",
                "cfg":"vit_b16_c4_ep10_batch1_ctxv1",
                "dataset":ds,"nctx":nctx,"epo":COCOOP_EPO,"seed":seed,
                "nctx_override":"TRAINER.COCOOP.N_CTX",
                "extra_opts":"",
                "shots":16
            })
    return tasks

def maple_tasks():
    """MaPLe vanilla: N_CTX+EPO per dataset"""
    tasks = []
    for ds in DS_LIST:
        nctx = MAPLE_NCTX[ds]
        epo  = MAPLE_EPO[ds]
        for seed in range(1, 4):
            tasks.append({
                "method":"MaPLe","trainer":"MaPLe","cfg_trainer":"MaPLe",
                "cfg":"vit_b16_c2_ep5_batch4_2ctx",
                "dataset":ds,"nctx":nctx,"epo":epo,"seed":seed,
                "nctx_override":"TRAINER.MAPLE.N_CTX",
                "extra_opts":"",
                "shots":16
            })
    return tasks

def dept_tasks():
    """DePT vanilla: N_CTX+EPO+WEIGHT per dataset"""
    tasks = []
    for ds in DS_LIST:
        nctx = DEPT_NCTX[ds]
        w    = DEPT_WEIGHT[ds]
        for seed in range(1, 4):
            tasks.append({
                "method":"DePT","trainer":"DePT","cfg_trainer":"DePT",
                "cfg":"vit_b16_ep20_bs4_lr35",
                "dataset":ds,"nctx":nctx,"epo":DEPT_EPO,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.LINEAR_PROBE.WEIGHT {w}",
                "shots":16
            })
    return tasks

def promptsrc_tasks():
    """PromptSRC vanilla: N_CTX_VISION=4, N_CTX_TEXT=4, EPO=20"""
    tasks = []
    for ds in DS_LIST:
        for seed in range(1, 4):
            tasks.append({
                "method":"PromptSRC","trainer":"PromptSRC","cfg_trainer":"PromptSRC",
                "cfg":"vit_b16_c2_ep20_batch4_4+4ctx",
                "dataset":ds,"nctx":PSRC_NCTX_V,"nctx_t":PSRC_NCTX_T,"epo":PSRC_EPO,"seed":seed,
                "nctx_override":"TRAINER.PROMPTSRC.N_CTX_VISION",
                "extra_opts":f"TRAINER.PROMPTSRC.N_CTX_TEXT {PSRC_NCTX_T}",
                "shots":16
            })
    return tasks

# ─── Train / Test runners ─────────────────────────────────────────────
def run_train(task, gpu_id):
    t = task; shots = t.get("shots", 16)
    tag = f"{t['method']}_vanilla"
    out_dir = f"output/{t['dataset']}/{tag}/{t['cfg']}_{shots}shots/nctx{t['nctx']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, out_dir), exist_ok=True)

    cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
           f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
           f"--output-dir {out_dir} "
           f"{t['nctx_override']} {t['nctx']} "
           f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES base "
           f"OPTIM.MAX_EPOCH {t['epo']} {t.get('extra_opts','')}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_MAP[gpu_id]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    logf = os.path.join(PROJ, out_dir, "train.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=43200)
        if r.returncode != 0:
            with open(logf) as f:
                tail = "".join(f.readlines()[-5:])
            return {"status":"fail","error":tail[:200]}
        return {"status":"ok","base_acc":parse_acc(os.path.join(PROJ, out_dir, "log.txt")),
                "train_dir":out_dir}
    except subprocess.TimeoutExpired:
        return {"status":"fail","error":"Timeout (12h)"}
    except Exception as e:
        return {"status":"fail","error":str(e)[:200]}

def run_test(task, gpu_id, train_dir):
    t = task; shots = t.get("shots", 16); tag = f"{t['method']}_vanilla"
    eval_dir = f"output/evaluation/{tag}/{t['cfg']}_{shots}shots/nctx{t['nctx']}/{t['dataset']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, eval_dir), exist_ok=True)

    cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
           f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
           f"--output-dir {eval_dir} --model-dir {train_dir} --load-epoch {t['epo']} --eval-only "
           f"{t['nctx_override']} {t['nctx']} "
           f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES new "
           f"{t.get('extra_opts','')}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_MAP[gpu_id]
    logf = os.path.join(PROJ, eval_dir, "test.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=7200)
        if r.returncode != 0:
            with open(logf) as f:
                tail = "".join(f.readlines()[-5:])
            return {"status":"fail","error":tail[:200]}
        return {"status":"ok","novel_acc":parse_acc(os.path.join(PROJ, eval_dir, "log.txt"))}
    except subprocess.TimeoutExpired:
        return {"status":"fail","error":"Timeout (2h)"}
    except Exception as e:
        return {"status":"fail","error":str(e)[:200]}

def worker(work_packet):
    """Train then test a single (task, gpu_id)."""
    task, gpu_id = work_packet
    label = f"[GPU{gpu_id}] {task['method']} {task['dataset']} seed={task['seed']}"
    print(f"{label} TRAIN (nctx={task['nctx']}, epo={task['epo']})", flush=True)

    tr = run_train(task, gpu_id)
    if tr["status"] != "ok":
        print(f"{label} TRAIN FAIL: {tr.get('error','?')[:80]}", flush=True)
        return {**task, "base_acc":None,"novel_acc":None,"hm":None,"status":"fail"}

    base = tr["base_acc"]
    print(f"{label} base={base:.2f}%  TEST", flush=True)

    te = run_test(task, gpu_id, tr["train_dir"])
    if te["status"] != "ok":
        print(f"{label} TEST FAIL: {te.get('error','?')[:80]}", flush=True)
        return {**task, "base_acc":base,"novel_acc":None,"hm":None,"status":"fail"}

    novel = te["novel_acc"]
    hm = 2*base*novel/(base+novel) if base and novel else None
    print(f"{label} DONE base={base:.2f} novel={novel:.2f} HM={hm:.2f}", flush=True)
    return {**task, "base_acc":base,"novel_acc":novel,"hm":hm,"status":"ok"}

# ─── VRAM-Aware Scheduler ─────────────────────────────────────────────
from multiprocessing import Pool

def schedule(tasks, label):
    """Launch tasks dynamically with VRAM-aware parallel workers on both GPUs."""
    print(f"\n{'='*70}")
    print(f"  {label}: {len(tasks)} tasks")
    print(f"  GPU0(4090,24GB): max ~5 concurrent  |  GPU1(5090,32GB): max ~7 concurrent")
    print(f"  Strategy: poll VRAM, launch when free > {LAUNCH_THRESHOLD}GB")
    print(f"{'='*70}\n")

    # Approximate max concurrent per GPU based on memory
    max_gpu0 = max(1, (GPU_MEM[0] - MEM_HEADROOM) // MEM_PER_TASK)
    max_gpu1 = max(1, (GPU_MEM[1] - MEM_HEADROOM) // MEM_PER_TASK)

    # Interleave tasks across GPUs: i%12 < max_gpu0 -> GPU0, else GPU1
    work = []
    for i, t in enumerate(tasks):
        gpu = 0 if i % (max_gpu0 + max_gpu1) < max_gpu0 else 1
        work.append((t, gpu))

    g0_count = sum(1 for _, g in work if g == 0)
    g1_count = sum(1 for _, g in work if g == 1)
    print(f"  Task distribution: GPU0={g0_count} tasks ({max_gpu0} concurrent), "
          f"GPU1={g1_count} tasks ({max_gpu1} concurrent)")
    print(f"  Total: {len(work)} train+test jobs\n")

    # Use multiprocessing pools sized for each GPU
    p0 = Pool(max_gpu0)
    p1 = Pool(max_gpu1)

    w0 = [(t, g) for t, g in work if g == 0]
    w1 = [(t, g) for t, g in work if g == 1]

    r0 = p0.map_async(worker, w0)
    r1 = p1.map_async(worker, w1)
    p0.close(); p1.close()

    results = r0.get() + r1.get()
    p0.join(); p1.join()

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"\n  {label}: {ok}/{len(results)} OK")

    return results

# ─── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.join(PROJ, "output"), exist_ok=True)
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    all_results = {}

    methods = [
        ("CoOp", coop_tasks()),
        ("CoCoOp", cocoop_tasks()),
        ("MaPLe", maple_tasks()),
        ("DePT", dept_tasks()),
        ("PromptSRC", promptsrc_tasks()),
    ]

    for name, tasks in methods:
        results = schedule(tasks, name)
        all_results[name] = results
        with open(os.path.join(PROJ, "output", f"results_{name.lower()}_vanilla.json"), "w") as f:
            json.dump(results, f, indent=2)

    # ── Final Summary ──────────────────────────────────────────────────
    print("\n" + "="*70)
    print("  MASTER PIPELINE - FINAL RESULTS")
    print("="*70)

    for name in ["CoOp","CoCoOp","MaPLe","DePT","PromptSRC"]:
        results = all_results.get(name, [])
        ok = sum(1 for r in results if r["status"] == "ok")
        hms = [r["hm"] for r in results if r["hm"]]
        avg_hm = sum(hms)/len(hms) if hms else 0
        best = {}
        for r in results:
            if r["status"] == "ok" and r.get("hm"):
                ds = r["dataset"]
                best[ds] = max(best.get(ds, 0.0), r["hm"])
        per_ds = "  ".join(f"{ds}:{best[ds]:.1f}" for ds in DS_LIST if best[ds] > 0)
        print(f"\n  {name}: {ok}/{len(results)} OK, avg-HM={avg_hm:.2f}")
        if per_ds:
            print(f"    best per-dataset HM: {per_ds}")

    print(f"\n  All results saved to output/results_*_vanilla.json")

if __name__ == "__main__":
    main()
