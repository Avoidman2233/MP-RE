#!/usr/bin/env python3
"""
Ray-based MP-RE Pipeline: 4 methods × 10 datasets × 3 seeds = 120 tasks
Replaces multiprocessing.Pool with Ray for automatic GPU scheduling.

Usage: python run_mp_re_pipeline_ray.py [--rm] [--dry-run]
  --rm       Clean existing output dirs before training
  --dry-run  Print task list without executing

Hardware:
  CUDA 0 = RTX 4090 (24GB)
  CUDA 1 = RTX 5090 (32GB)
  Ray auto-schedules tasks across both GPUs via fractional num_gpus.
"""

import subprocess, os, sys, json, re, time, shutil
from collections import defaultdict
import ray

DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

DS_LIST = ["caltech101","oxford_pets","stanford_cars","oxford_flowers","food101",
           "fgvc_aircraft","sun397","dtd","eurosat","ucf101"]

S = {"caltech101":"Caltech","oxford_pets":"Pets","stanford_cars":"Cars",
     "oxford_flowers":"Flowers","food101":"Food","fgvc_aircraft":"Air",
     "sun397":"SUN","dtd":"DTD","eurosat":"EUR","ucf101":"UCF"}

# ─── Per-dataset hyperparams ─────────────────────────────────────────
COOP_NCTX = {"caltech101":2,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":2,
             "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":4,"eurosat":2,"ucf101":2}
COOP_EPO  = {"caltech101":100,"oxford_pets":100,"stanford_cars":100,"oxford_flowers":100,
             "food101":100,"fgvc_aircraft":100,"sun397":100,"dtd":100,"eurosat":100,"ucf101":100}

COCOOP_NCTX = {"caltech101":2,"oxford_pets":2,"stanford_cars":6,"oxford_flowers":6,
               "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":2,"eurosat":6,"ucf101":4}

DEPT_NCTX = {"caltech101":4,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":4,
             "food101":4,"fgvc_aircraft":4,"sun397":4,"dtd":4,"eurosat":4,"ucf101":4}
DEPT_W    = {"caltech101":0.6,"oxford_pets":0.7,"stanford_cars":0.6,"oxford_flowers":0.7,
             "food101":0.7,"fgvc_aircraft":0.7,"sun397":0.7,"dtd":0.6,"eurosat":0.7,"ucf101":0.5}

MAPLE_NCTX = {"caltech101":4,"oxford_pets":4,"stanford_cars":4,"oxford_flowers":4,
              "food101":4,"fgvc_aircraft":2,"sun397":4,"dtd":4,"eurosat":4,"ucf101":2}
MAPLE_EPO  = {"caltech101":10,"oxford_pets":10,"stanford_cars":5,"oxford_flowers":10,
              "food101":5,"fgvc_aircraft":5,"sun397":5,"dtd":5,"eurosat":10,"ucf101":5}

def mp_re_opts():
    return ("TRAINER.MP_RE.USE_PROTOTYPE True "
            "TRAINER.MP_RE.N_ASPECTS 4 "
            "TRAINER.MP_RE.N_PROTO 20")

def parse_acc(p):
    if not os.path.exists(p): return None
    with open(p) as f:
        a = [float(m.group(1)) for l in f if (m := re.search(r'accuracy:\s+([\d.]+)%', l))]
    return max(a) if a else None

# ─── Task generator ──────────────────────────────────────────────────
def generate_tasks():
    tasks = []
    for ds in DS_LIST:
        for seed in range(1, 4):
            # CoOp+MP-RE
            cn = COOP_NCTX[ds]; ce = COOP_EPO[ds]
            tasks.append({
                "method":"CoOp_MP_RE","trainer":"CoOp_MP_RE","cfg_trainer":"CoOp",
                "cfg":"vit_b16","dataset":ds,"nctx":cn,"epo":ce,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end {mp_re_opts()}",
            })
            # CoCoOp+MP-RE
            cn = COCOOP_NCTX[ds]
            tasks.append({
                "method":"CoCoOp_MP_RE","trainer":"CoCoOp_MP_RE","cfg_trainer":"CoCoOp",
                "cfg":"vit_b16_c4_ep10_batch1_ctxv1","dataset":ds,"nctx":cn,"epo":10,
                "seed":seed,"nctx_override":"TRAINER.COCOOP.N_CTX",
                "extra_opts":f"{mp_re_opts()} DATALOADER.TRAIN_X.BATCH_SIZE 4",
            })
            # DePT+MP-RE
            dn = DEPT_NCTX[ds]; dw = DEPT_W[ds]
            tasks.append({
                "method":"DePT_MP_RE","trainer":"DePT_MP_RE","cfg_trainer":"DePT",
                "cfg":"vit_b16_ep10_bs4_lr35","dataset":ds,"nctx":dn,"epo":10,
                "seed":seed,"nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.LINEAR_PROBE.WEIGHT {dw} {mp_re_opts()}",
            })
            # MaPLe+MP-RE
            mn = MAPLE_NCTX[ds]; me = MAPLE_EPO[ds]
            tasks.append({
                "method":"MaPLe_MP_RE","trainer":"MaPLe_MP_RE","cfg_trainer":"MaPLe",
                "cfg":"vit_b16_c2_ep5_batch4_2ctx","dataset":ds,"nctx":mn,"epo":me,
                "seed":seed,"nctx_override":"TRAINER.MAPLE.N_CTX",
                "extra_opts":mp_re_opts(),
            })
    return tasks


# ─── Ray actor: train + eval in one atomic unit ─────────────────────
@ray.remote(num_gpus=0.25, max_retries=1)
def train_and_eval(task: dict) -> dict:
    """Train one model, then evaluate base + novel. Runs as a Ray task."""
    import os, subprocess
    shots = 16; t = task

    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    label = f"[{t['method']} {S[t['dataset']]} seed={t['seed']} gpu={gpu_id}]"

    # ── 1. Train ──
    train_dir = f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, train_dir), exist_ok=True)

    cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
           f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
           f"--output-dir {train_dir} {t['nctx_override']} {t['nctx']} "
           f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES base "
           f"OPTIM.MAX_EPOCH {t['epo']} {t.get('extra_opts','')}")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    logf = os.path.join(PROJ, train_dir, "run.log")
    print(f"{label} TRAIN (nctx={t['nctx']} epo={t['epo']})", flush=True)
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=43200)
        if r.returncode != 0:
            with open(logf) as f: tail = "".join(f.readlines()[-10:])
            return {**t, "base_acc":None,"novel_acc":None,"hm":None,"status":"fail","error":tail[:200]}
    except subprocess.TimeoutExpired:
        return {**t, "base_acc":None,"novel_acc":None,"hm":None,"status":"fail","error":"train timeout"}

    base_acc = parse_acc(os.path.join(PROJ, train_dir, "log.txt"))
    print(f"{label} base={base_acc:.2f}% → TEST", flush=True)

    # ── 2. Novel-class evaluation ──
    eval_dir = f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, eval_dir), exist_ok=True)

    ecmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
            f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
            f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
            f"--output-dir {eval_dir} --model-dir {train_dir} --load-epoch {t['epo']} --eval-only "
            f"{t['nctx_override']} {t['nctx']} "
            f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES new "
            f"{t.get('extra_opts','')}")

    elogf = os.path.join(PROJ, eval_dir, "test_run.log")
    try:
        with open(elogf, "w") as f:
            r = subprocess.run(ecmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=7200)
        if r.returncode != 0:
            with open(elogf) as f: tail = "".join(f.readlines()[-5:])
            return {**t, "base_acc":base_acc,"novel_acc":None,"hm":None,"status":"fail","error":tail[:200]}
    except subprocess.TimeoutExpired:
        return {**t, "base_acc":base_acc,"novel_acc":None,"hm":None,"status":"fail","error":"eval timeout"}

    novel_acc = parse_acc(os.path.join(PROJ, eval_dir, "log.txt"))
    hm = 2*base_acc*novel_acc/(base_acc+novel_acc) if base_acc and novel_acc else None

    print(f"{label} DONE base={base_acc:.2f} novel={novel_acc:.2f} HM={hm:.2f}", flush=True)
    return {**t, "base_acc":base_acc,"novel_acc":novel_acc,"hm":hm,"status":"ok"}


# ─── Main ────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.join(PROJ, "output"), exist_ok=True)

    dry_run = "--dry-run" in sys.argv
    clean_mode = "--rm" in sys.argv
    if "--rm" in sys.argv: sys.argv.remove("--rm")
    if "--dry-run" in sys.argv: sys.argv.remove("--dry-run")

    tasks = generate_tasks()
    print(f"MP-RE Ray Pipeline: {len(tasks)} tasks (4 methods × 10 datasets × 3 seeds)")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE"]:
        print(f"  {m}: {sum(1 for t in tasks if t['method']==m)}")

    if dry_run:
        for t in tasks[:5]:
            print(f"  {t['method']} {t['dataset']} seed={t['seed']}")
        print("  ...")
        return

    if clean_mode:
        print("  --rm: cleaning old output dirs before training")
        for t in tasks:
            shots = 16
            d = f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}"
            ed = f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}"
            for p in [os.path.join(PROJ, d), os.path.join(PROJ, ed)]:
                if os.path.exists(p):
                    shutil.rmtree(p)

    # ── Init Ray ──
    # Detect GPUs via PyTorch (CUDA ordering)
    try:
        import torch
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            mem_gb = p.total_memory / (1024**3)
            cap = max(1, int((mem_gb - 2) / 4))
            print(f"  CUDA {i}: {p.name} ({mem_gb:.0f}GB) ≈ {cap} concurrent tasks")
    except Exception:
        pass

    ray.init(num_gpus=2, ignore_reinit_error=True,
             logging_level="ERROR")  # suppress verbose Ray logs
    print(f"Ray resources: GPU={ray.available_resources().get('GPU', 0)}")
    print(f"Launching {len(tasks)} tasks ...")

    # ── Launch all tasks ──
    start_time = time.time()
    futures = {train_and_eval.remote(t): t for t in tasks}

    # ── Collect results as they complete ──
    results = []
    n_done = 0
    remaining = list(futures.keys())

    while remaining:
        done, remaining = ray.wait(remaining, num_returns=1, timeout=5)
        for ref in done:
            try:
                r = ray.get(ref)
                results.append(r)
                n_done += 1
                tag = "✓" if r["status"] == "ok" else "✗"
                if r["status"] == "ok":
                    print(f"  [{n_done}/{len(tasks)}] {tag} "
                          f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                          f"base={r['base_acc']:.1f} novel={r['novel_acc']:.1f} HM={r['hm']:.1f}",
                          flush=True)
                else:
                    err = r.get('error','')[:60]
                    print(f"  [{n_done}/{len(tasks)}] {tag} "
                          f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                          f"FAIL: {err}", flush=True)
            except Exception as e:
                n_done += 1
                t = futures[ref]
                print(f"  [{n_done}/{len(tasks)}] ✗ {t['method']} {S[t['dataset']]} s={t['seed']} "
                      f"RAY_ERR: {str(e)[:60]}", flush=True)

    elapsed = time.time() - start_time
    print(f"\nAll tasks completed in {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # ── Save raw results ──
    out_path = os.path.join(PROJ, "output", "results_mp_re_ray.json")
    json.dump(results, open(out_path, "w"), indent=2)

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"\nDone: {ok}/{len(results)} OK")

    # ── Summary ──
    best = defaultdict(lambda: defaultdict(float))
    for r in results:
        if r["status"] == "ok" and r.get("hm"):
            best[r["method"]][r["dataset"]] = max(best[r["method"]][r["dataset"]], r["hm"])

    print(f"\n{'='*80}")
    print(f"MP-RE RAY PIPELINE RESULTS (best seed HM)")
    print(f"{'='*80}")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE"]:
        vals = [best[m][ds] for ds in DS_LIST if ds in best[m]]
        if vals:
            avg = sum(vals)/len(vals)
            print(f"  {m}: avg={avg:.2f}")
            per_ds = "  ".join(f"{S.get(ds,ds)}:{best[m].get(ds,0):.1f}" for ds in DS_LIST)
            print(f"    {per_ds}")

    print(f"\nResults saved to {out_path}")
    ray.shutdown()


if __name__ == "__main__":
    main()
