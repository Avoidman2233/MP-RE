#!/usr/bin/env python3
"""
MAPE v2 Pipeline: 4 methods × 10 datasets × 3 seeds = 120 tasks
Uses Ray with per-GPU custom resources for proper multi-GPU scheduling.

Key design:
  - Each physical GPU is a separate Ray custom resource (gpu_5090, gpu_4090)
  - Ray schedules tasks to GPUs based on resource availability
  - VRAM safety gate inside each task (waits if VRAM < 8GB)
  - Tasks alternate between GPUs for even load distribution

Usage: python run_mp_re_pipeline_ray.py [--dry-run] [--rm] [--skip-vram-check]

Hardware:
  CUDA 0 = RTX 5090 (32GB) → 4 concurrent tasks  (resource: gpu_5090)
  CUDA 1 = RTX 4090 (24GB) → 3 concurrent tasks  (resource: gpu_4090)
"""

import subprocess, os, sys, json, re, time, shutil
from collections import defaultdict
import ray

DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

DS_LIST = ["caltech101","oxford_pets","stanford_cars","oxford_flowers","food101",
           "fgvc_aircraft","dtd","eurosat","ucf101"]
DS_LIST_LAST = ["sun397"]  # Processed separately after all other datasets complete

S = {"caltech101":"Caltech","oxford_pets":"Pets","stanford_cars":"Cars",
     "oxford_flowers":"Flowers","food101":"Food","fgvc_aircraft":"Air",
     "sun397":"SUN","dtd":"DTD","eurosat":"EUR","ucf101":"UCF"}

# ─── GPU topology ────────────────────────────────────────────────────
# Using GPU UUIDs for CUDA_VISIBLE_DEVICES — immune to enumeration order.
# nvidia-smi indices (unaffected by CUDA_VISIBLE_DEVICES):
#   nvidia-smi GPU 0 = RTX 5090 (UUID: GPU-1a368812-...)
#   nvidia-smi GPU 1 = RTX 4090 (UUID: GPU-3d855320-...)
GPU_CONFIG = {
    "gpu_5090": {
        "cuda_dev": "GPU-1a368812-8fb8-a474-2f26-16c6b9a425e3",  # UUID, not index
        "nvidia_smi_id": 0,
        "max_tasks": 4,
        "name": "RTX 5090",
    },
    "gpu_4090": {
        "cuda_dev": "GPU-3d855320-319e-9220-2c92-87553bbe4b7f",  # UUID, not index
        "nvidia_smi_id": 1,
        "max_tasks": 3,
        "name": "RTX 4090",
    },
}
GPU_RESOURCES = list(GPU_CONFIG.keys())  # ["gpu_5090", "gpu_4090"]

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
            "TRAINER.MP_RE.N_PROTO 20 "
            "TRAINER.MP_RE.TEMPLATE_DIR templates_deepseek")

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
            cn = COOP_NCTX[ds]; ce = COOP_EPO[ds]
            tasks.append({
                "method":"CoOp_MP_RE","trainer":"CoOp_MP_RE","cfg_trainer":"CoOp",
                "cfg":"vit_b16","dataset":ds,"nctx":cn,"epo":ce,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end {mp_re_opts()}",
            })
            cn = COCOOP_NCTX[ds]
            tasks.append({
                "method":"CoCoOp_MP_RE","trainer":"CoCoOp_MP_RE","cfg_trainer":"CoCoOp",
                "cfg":"vit_b16_c4_ep10_batch1_ctxv1","dataset":ds,"nctx":cn,"epo":10,
                "seed":seed,"nctx_override":"TRAINER.COCOOP.N_CTX",
                "extra_opts":f"{mp_re_opts()} DATALOADER.TRAIN_X.BATCH_SIZE 4",
            })
            dn = DEPT_NCTX[ds]; dw = DEPT_W[ds]
            tasks.append({
                "method":"DePT_MP_RE","trainer":"DePT_MP_RE","cfg_trainer":"DePT",
                "cfg":"vit_b16_ep10_bs4_lr35","dataset":ds,"nctx":dn,"epo":10,
                "seed":seed,"nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.LINEAR_PROBE.WEIGHT {dw} {mp_re_opts()}",
            })
            mn = MAPLE_NCTX[ds]; me = MAPLE_EPO[ds]
            tasks.append({
                "method":"MaPLe_MP_RE","trainer":"MaPLe_MP_RE","cfg_trainer":"MaPLe",
                "cfg":"vit_b16_c2_ep5_batch4_2ctx","dataset":ds,"nctx":mn,"epo":me,
                "seed":seed,"nctx_override":"TRAINER.MAPLE.N_CTX",
                "extra_opts":mp_re_opts(),
            })
    return tasks


# ═══════════════════════════════════════════════════════════════════════
# VRAM safety gate (per-task, inside Ray actor)
# ═══════════════════════════════════════════════════════════════════════

VRAM_MIN_FREE_MB = 8192
VRAM_CHECK_INTERVAL = 15
VRAM_CHECK_TIMEOUT = 1800
SKIP_VRAM_CHECK = False

def get_free_vram_mb(gpu_id: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
             "-i", str(gpu_id)], universal_newlines=True, timeout=5)
        return int(out.strip().split("\n")[0])
    except Exception:
        return 99999

def wait_for_vram(phys_gpu_id: int, min_free_mb=VRAM_MIN_FREE_MB,
                  timeout=VRAM_CHECK_TIMEOUT) -> bool:
    """Block until the assigned physical GPU has enough free VRAM."""
    if SKIP_VRAM_CHECK:
        return True
    start = time.time()
    while time.time() - start < timeout:
        free = get_free_vram_mb(phys_gpu_id)
        if free >= min_free_mb:
            return True
        print(f"  [VRAM-GATE] GPU{phys_gpu_id} free={free}MB < {min_free_mb}MB "
              f"— waiting {VRAM_CHECK_INTERVAL}s...", flush=True)
        time.sleep(VRAM_CHECK_INTERVAL)
    print(f"  [VRAM-GATE] GPU{phys_gpu_id} TIMEOUT after {timeout}s", flush=True)
    return False


# ═══════════════════════════════════════════════════════════════════════
# Ray remote function: train + eval on a specific GPU
# ═══════════════════════════════════════════════════════════════════════

def _make_remote_fn(gpu_resource: str):
    """Create a Ray remote function pinned to a specific GPU resource.

    Ray schedules tasks based on custom resource availability.
    gpu_5090 → only runs on the 5090, gpu_4090 → only on the 4090.
    Ray automatically queues tasks when resources are exhausted.
    """
    cfg = GPU_CONFIG[gpu_resource]
    cuda_dev = cfg["cuda_dev"]          # for CUDA_VISIBLE_DEVICES
    nvidia_id = cfg["nvidia_smi_id"]    # for nvidia-smi VRAM queries
    gpu_name = cfg["name"]
    # Each task consumes 1/max_tasks of the GPU resource
    resource_frac = 1.0 / cfg["max_tasks"]

    @ray.remote(resources={gpu_resource: resource_frac}, max_retries=1)
    def _train_and_eval(task: dict) -> dict:
        import os, subprocess
        shots = 16; t = task

        label = f"[{gpu_name}] {t['method']} {S[t['dataset']]} seed={t['seed']}"

        # ── 1. Train ──
        train_dir = (f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/"
                     f"nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}")
        os.makedirs(os.path.join(PROJ, train_dir), exist_ok=True)

        cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
               f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
               f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
               f"--output-dir {train_dir} {t['nctx_override']} {t['nctx']} "
               f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES base "
               f"OPTIM.MAX_EPOCH {t['epo']} {t.get('extra_opts','')}")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_dev)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        wait_for_vram(nvidia_id)

        logf = os.path.join(PROJ, train_dir, "run.log")
        print(f"{label} TRAIN (nctx={t['nctx']} epo={t['epo']})", flush=True)
        try:
            with open(logf, "w") as f:
                r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                                   stdout=f, stderr=subprocess.STDOUT, timeout=43200)
            if r.returncode != 0:
                with open(logf) as f: tail = "".join(f.readlines()[-10:])
                return {**t, "base_acc":None,"novel_acc":None,"hm":None,
                        "status":"fail","error":tail[:200]}
        except subprocess.TimeoutExpired:
            return {**t, "base_acc":None,"novel_acc":None,"hm":None,
                    "status":"fail","error":"train timeout"}
        except Exception as e:
            return {**t, "base_acc":None,"novel_acc":None,"hm":None,
                    "status":"fail","error":f"train exception: {str(e)[:180]}"}

        # Parse training accuracy from run.log (always available, captures full stdout).
        # fallback to log.txt for legacy task compatibility.
        base_acc = parse_acc(os.path.join(PROJ, train_dir, "run.log"))
        if base_acc is None:
            base_acc = parse_acc(os.path.join(PROJ, train_dir, "log.txt"))
        if base_acc is None:
            return {**t, "base_acc":None,"novel_acc":None,"hm":None,
                    "status":"fail","error":"train acc parse failed"}
        print(f"{label} base={base_acc:.2f}% → TEST", flush=True)

        # ── 2. Novel-class evaluation ──
        eval_dir = (f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/"
                    f"nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}")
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
                return {**t, "base_acc":base_acc,"novel_acc":None,"hm":None,
                        "status":"fail","error":tail[:200]}
        except subprocess.TimeoutExpired:
            return {**t, "base_acc":base_acc,"novel_acc":None,"hm":None,
                    "status":"fail","error":"eval timeout"}
        except Exception as e:
            return {**t, "base_acc":base_acc,"novel_acc":None,"hm":None,
                    "status":"fail","error":f"eval exception: {str(e)[:180]}"}

        novel_acc = parse_acc(os.path.join(PROJ, eval_dir, "test_run.log"))
        if novel_acc is None:
            novel_acc = parse_acc(os.path.join(PROJ, eval_dir, "log.txt"))
        hm = 2*base_acc*novel_acc/(base_acc+novel_acc) if base_acc and novel_acc else None

        print(f"{label} DONE base={base_acc:.2f} novel={novel_acc:.2f} HM={hm:.2f}", flush=True)
        return {**t, "base_acc":base_acc,"novel_acc":novel_acc,"hm":hm,"status":"ok"}

    # Attach metadata for the scheduler
    _train_and_eval._gpu_resource = gpu_resource
    _train_and_eval._cuda_dev = cuda_dev
    return _train_and_eval


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(os.path.join(PROJ, "output"), exist_ok=True)

    global SKIP_VRAM_CHECK
    dry_run = "--dry-run" in sys.argv
    clean_mode = "--rm" in sys.argv
    if "--rm" in sys.argv: sys.argv.remove("--rm")
    if "--dry-run" in sys.argv: sys.argv.remove("--dry-run")
    if "--skip-vram-check" in sys.argv:
        SKIP_VRAM_CHECK = True
        sys.argv.remove("--skip-vram-check")

    tasks = generate_tasks()
    print(f"MAPE Pipeline: {len(tasks)} tasks (4 methods × 10 datasets × 3 seeds)")
    print(f"  VRAM guard: {'DISABLED' if SKIP_VRAM_CHECK else f'≥{VRAM_MIN_FREE_MB//1024}GB free per GPU'}")
    for gpu_res in GPU_RESOURCES:
        cfg = GPU_CONFIG[gpu_res]
        print(f"  {cfg['name']} (CUDA={cfg['cuda_dev']} nvidia-smi={cfg['nvidia_smi_id']}): max {cfg['max_tasks']} concurrent  "
              f"[Ray resource: {gpu_res}]")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE"]:
        print(f"  {m}: {sum(1 for t in tasks if t['method']==m)}")

    if dry_run:
        for t in tasks[:5]:
            print(f"  {t['method']} {t['dataset']} seed={t['seed']}")
        print("  ...")
        return

    if clean_mode:
        print("  --rm: cleaning old output dirs")
        for t in tasks:
            shots = 16
            for stage in ["train", "eval"]:
                if stage == "train":
                    d = f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}"
                else:
                    d = f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}"
                p = os.path.join(PROJ, d)
                if os.path.exists(p):
                    shutil.rmtree(p)

    # ── Init Ray with per-GPU custom resources ──
    # Each GPU is a separate resource pool: Ray can schedule 4 tasks on
    # 5090 and 3 on 4090 simultaneously, with proper queuing.
    ray_resources = {}
    for gpu_res in GPU_RESOURCES:
        ray_resources[gpu_res] = 1  # 1.0 = full GPU, tasks consume fraction

    ray.init(resources=ray_resources, ignore_reinit_error=True,
             logging_level="ERROR")
    print(f"Ray resources: {ray.available_resources()}")
    print(f"Launching {len(tasks)} tasks ...")

    # ── Create per-GPU remote functions ──
    remote_fns = {res: _make_remote_fn(res) for res in GPU_RESOURCES}

    # ── Dynamic scheduler: shared task queue, refill GPU on completion ──
    # Tasks are NOT pre-assigned. When a GPU finishes a task, it pulls
    # the next one from the shared queue. Faster GPUs naturally process
    # more tasks. No GPU sits idle while work remains.
    pending = list(tasks)
    all_task_count = len(tasks) + len(DS_LIST_LAST) * 4 * 3  # 4 methods × 3 seeds per last-dataset
    running = {}        # ref → (task, gpu_res)
    gpu_running = {res: 0 for res in GPU_RESOURCES}
    results = []
    n_done = 0
    start_time = time.time()

    # Initial fill: launch up to max_tasks on each GPU
    for gpu_res in GPU_RESOURCES:
        cfg = GPU_CONFIG[gpu_res]
        while gpu_running[gpu_res] < cfg["max_tasks"] and pending:
            task = pending.pop(0)
            ref = remote_fns[gpu_res].remote(task)
            running[ref] = (task, gpu_res)
            gpu_running[gpu_res] += 1
    print(f"  Initial: 5090={gpu_running['gpu_5090']} running, "
          f"4090={gpu_running['gpu_4090']} running, "
          f"{len(pending)} queued")

    # ── Dynamic dispatch loop ──
    while running:
        done_refs, _ = ray.wait(list(running.keys()), num_returns=1, timeout=10)
        for ref in done_refs:
            task, gpu_res = running.pop(ref)
            gpu_running[gpu_res] -= 1

            try:
                r = ray.get(ref)
            except Exception as e:
                r = {**task, "base_acc": None, "novel_acc": None, "hm": None,
                     "status": "fail", "error": f"RAY_ERR: {str(e)[:200]}"}

            results.append(r)
            n_done += 1
            tag = "✓" if r["status"] == "ok" else "✗"
            if r["status"] == "ok":
                print(f"  [{n_done}/{len(tasks)}] {tag} "
                      f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                      f"base={r['base_acc']:.1f} novel={r['novel_acc']:.1f} HM={r['hm']:.1f}",
                      flush=True)
            else:
                err = r.get('error', '')[:120]
                print(f"  [{n_done}/{len(tasks)}] {tag} "
                      f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                      f"FAIL: {err}", flush=True)

            # Refill: launch next task on the SAME GPU (keeps GPU at max util)
            max_t = GPU_CONFIG[gpu_res]["max_tasks"]
            while gpu_running[gpu_res] < max_t and pending:
                next_task = pending.pop(0)
                new_ref = remote_fns[gpu_res].remote(next_task)
                running[new_ref] = (next_task, gpu_res)
                gpu_running[gpu_res] += 1

    elapsed = time.time() - start_time
    print(f"\nMain tasks completed in {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # ── SUN397: process after all other datasets complete ──
    if DS_LIST_LAST:
        print(f"\n{'='*60}")
        print(f"  Starting SUN397 (last dataset, {len(DS_LIST_LAST)*4*3} tasks)")
        print(f"{'='*60}")
        last_tasks = []
        for ds in DS_LIST_LAST:
            for seed in range(1, 4):
                cn = COOP_NCTX[ds]; ce = COOP_EPO[ds]
                last_tasks.append({
                    "method":"CoOp_MP_RE","trainer":"CoOp_MP_RE","cfg_trainer":"CoOp",
                    "cfg":"vit_b16","dataset":ds,"nctx":cn,"epo":ce,"seed":seed,
                    "nctx_override":"TRAINER.COOP.N_CTX",
                    "extra_opts":f"TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end {mp_re_opts()}",
                })
                cn = COCOOP_NCTX[ds]
                last_tasks.append({
                    "method":"CoCoOp_MP_RE","trainer":"CoCoOp_MP_RE","cfg_trainer":"CoCoOp",
                    "cfg":"vit_b16_c4_ep10_batch1_ctxv1","dataset":ds,"nctx":cn,"epo":10,
                    "seed":seed,"nctx_override":"TRAINER.COCOOP.N_CTX",
                    "extra_opts":f"{mp_re_opts()} DATALOADER.TRAIN_X.BATCH_SIZE 4",
                })
                dn = DEPT_NCTX[ds]; dw = DEPT_W[ds]
                last_tasks.append({
                    "method":"DePT_MP_RE","trainer":"DePT_MP_RE","cfg_trainer":"DePT",
                    "cfg":"vit_b16_ep10_bs4_lr35","dataset":ds,"nctx":dn,"epo":10,
                    "seed":seed,"nctx_override":"TRAINER.COOP.N_CTX",
                    "extra_opts":f"TRAINER.LINEAR_PROBE.WEIGHT {dw} {mp_re_opts()}",
                })
                mn = MAPLE_NCTX[ds]; me = MAPLE_EPO[ds]
                last_tasks.append({
                    "method":"MaPLe_MP_RE","trainer":"MaPLe_MP_RE","cfg_trainer":"MaPLe",
                    "cfg":"vit_b16_c2_ep5_batch4_2ctx","dataset":ds,"nctx":mn,"epo":me,
                    "seed":seed,"nctx_override":"TRAINER.MAPLE.N_CTX",
                    "extra_opts":mp_re_opts(),
                })

        pending = list(last_tasks)
        running = {}
        gpu_running = {res: 0 for res in GPU_RESOURCES}
        for gpu_res in GPU_RESOURCES:
            cfg = GPU_CONFIG[gpu_res]
            while gpu_running[gpu_res] < cfg["max_tasks"] and pending:
                task = pending.pop(0)
                ref = remote_fns[gpu_res].remote(task)
                running[ref] = (task, gpu_res)
                gpu_running[gpu_res] += 1

        while running:
            done_refs, _ = ray.wait(list(running.keys()), num_returns=1, timeout=10)
            for ref in done_refs:
                task, gpu_res = running.pop(ref)
                gpu_running[gpu_res] -= 1
                try:
                    r = ray.get(ref)
                except Exception as e:
                    r = {**task, "base_acc": None, "novel_acc": None, "hm": None,
                         "status": "fail", "error": f"RAY_ERR: {str(e)[:200]}"}
                results.append(r)
                n_done += 1
                tag = "✓" if r["status"] == "ok" else "✗"
                if r["status"] == "ok":
                    print(f"  [{n_done}/{all_task_count}] {tag} "
                          f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                          f"base={r['base_acc']:.1f} novel={r['novel_acc']:.1f} HM={r['hm']:.1f}",
                          flush=True)
                else:
                    err = r.get('error', '')[:120]
                    print(f"  [{n_done}/{all_task_count}] {tag} "
                          f"{r['method']:>14s} {S[r['dataset']]:>5s} s={r['seed']} "
                          f"FAIL: {err}", flush=True)

                max_t = GPU_CONFIG[gpu_res]["max_tasks"]
                while gpu_running[gpu_res] < max_t and pending:
                    next_task = pending.pop(0)
                    new_ref = remote_fns[gpu_res].remote(next_task)
                    running[new_ref] = (next_task, gpu_res)
                    gpu_running[gpu_res] += 1

    total_elapsed = time.time() - start_time
    print(f"\nAll tasks completed in {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")

    # ── Save results ──
    out_path = os.path.join(PROJ, "output", "results_mp_re.json")
    json.dump(results, open(out_path, "w"), indent=2)

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"\nDone: {ok}/{len(results)} OK  |  {len(results)-ok} failed")

    # ── Summary ──
    all_ds = DS_LIST + DS_LIST_LAST
    best = defaultdict(lambda: defaultdict(float))
    avgs = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r["status"] == "ok" and r.get("hm"):
            ds = r["dataset"]; m = r["method"]
            best[m][ds] = max(best[m][ds], r["hm"])
            avgs[m][ds].append(r["hm"])

    avg_hm = {m: {ds: round(sum(v)/len(v),2) for ds,v in d.items()} for m,d in avgs.items()}

    print(f"\n{'='*80}")
    print(f"MAPE PIPELINE RESULTS (best seed HM)")
    print(f"{'='*80}")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE"]:
        vals = [best[m][ds] for ds in all_ds if ds in best[m]]
        if vals:
            a = sum(vals)/len(vals)
            print(f"  {m}: avg={a:.2f}")
            per_ds = "  ".join(f"{S.get(ds,ds)}:{best[m].get(ds,0):.1f}" for ds in all_ds)
            print(f"    {per_ds}")

    print(f"\n{'='*80}")
    print(f"MAPE PIPELINE RESULTS (avg seed HM)")
    print(f"{'='*80}")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE"]:
        vals = [avg_hm[m][ds] for ds in all_ds if ds in avg_hm[m]]
        if vals:
            a = sum(vals)/len(vals)
            print(f"  {m}: avg={a:.2f}")
            per_ds = "  ".join(f"{S.get(ds,ds)}:{avg_hm[m].get(ds,0):.1f}" for ds in all_ds)
            print(f"    {per_ds}")

    results_payload = {
        "best_hm": {m: dict(best[m]) for m in best},
        "avg_hm": {m: dict(avg_hm[m]) for m in avg_hm},
        "tasks": results,
    }
    json.dump(results_payload, open(out_path, "w"), indent=2)

    print(f"\nResults saved to {out_path}")
    ray.shutdown()


if __name__ == "__main__":
    main()
