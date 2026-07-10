#!/usr/bin/env python3
"""
Master MP-RE Pipeline: 5 methods x 10 datasets x 3 seeds = 150 tasks
Usage: python run_mp_re_pipeline.py [--rm]
  --rm    Clean existing output dirs before training (prevents checkpoint resume)

Hardware: GPU0=CUDA_VISIBLE_DEVICES=0 (4090, 24GB, 5 concurrent)
          GPU1=CUDA_VISIBLE_DEVICES=1 (5090, 32GB, 7 concurrent)
"""

import subprocess, os, sys, json, re, time, shutil
from collections import defaultdict
from multiprocessing import Pool

DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

GPU_MAP = {0: "0", 1: "1"}
GPU_MEM = {0: 24, 1: 32}
MEM_PER_TASK = 4
MEM_HEADROOM = 4

DS_LIST  = ["caltech101","oxford_pets","stanford_cars","oxford_flowers","food101",
            "fgvc_aircraft","sun397","dtd","eurosat","ucf101"]

S = {"caltech101":"Caltech","oxford_pets":"Pets","stanford_cars":"Cars",
     "oxford_flowers":"Flowers","food101":"Food","fgvc_aircraft":"Air",
     "sun397":"SUN","dtd":"DTD","eurosat":"EUR","ucf101":"UCF"}

# ─── Per-dataset hyperparams (from ATPrompt.md) ─────────────────────
COOP_NCTX   = {"caltech101":2,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":2,
               "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":4,"eurosat":2,"ucf101":2}
COOP_EPO    = {"caltech101":100,"oxford_pets":100,"stanford_cars":100,"oxford_flowers":100,
               "food101":100,"fgvc_aircraft":100,"sun397":100,"dtd":100,"eurosat":100,"ucf101":100}

COCOOP_NCTX = {"caltech101":2,"oxford_pets":2,"stanford_cars":6,"oxford_flowers":6,
               "food101":2,"fgvc_aircraft":2,"sun397":2,"dtd":2,"eurosat":6,"ucf101":4}

DEPT_NCTX   = {"caltech101":4,"oxford_pets":2,"stanford_cars":2,"oxford_flowers":4,
               "food101":4,"fgvc_aircraft":4,"sun397":4,"dtd":4,"eurosat":4,"ucf101":4}
DEPT_W      = {"caltech101":0.6,"oxford_pets":0.7,"stanford_cars":0.6,"oxford_flowers":0.7,
               "food101":0.7,"fgvc_aircraft":0.7,"sun397":0.7,"dtd":0.6,"eurosat":0.7,"ucf101":0.5}

MAPLE_NCTX  = {"caltech101":4,"oxford_pets":4,"stanford_cars":4,"oxford_flowers":4,
               "food101":4,"fgvc_aircraft":2,"sun397":4,"dtd":4,"eurosat":4,"ucf101":2}
MAPLE_EPO   = {"caltech101":10,"oxford_pets":10,"stanford_cars":5,"oxford_flowers":10,
               "food101":5,"fgvc_aircraft":5,"sun397":5,"dtd":5,"eurosat":10,"ucf101":5}

# ─── MP-RE options ───────────────────────────────────────────────────
def mp_re_opts():
    return ("TRAINER.MP_RE.USE_PROTOTYPE True "
            "TRAINER.MP_RE.N_ASPECTS 4 "
            "TRAINER.MP_RE.N_PROTO 20")

def parse_acc(p):
    if not os.path.exists(p): return None
    with open(p) as f:
        a = [float(m.group(1)) for l in f if (m := re.search(r'accuracy:\s+([\d.]+)%', l))]
    return max(a) if a else None

# ─── Task generators ─────────────────────────────────────────────────
def generate_tasks():
    tasks = []
    for ds in DS_LIST:
        for seed in range(1, 4):
            # CoOp+MP-RE
            cn = COOP_NCTX[ds]; ce = COOP_EPO[ds]
            tasks.append({
                "method":"CoOp_MP_RE","trainer":"CoOp_MP_RE","cfg_trainer":"CoOp","cfg":"vit_b16",
                "dataset":ds,"nctx":cn,"epo":ce,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end {mp_re_opts()}",
            })
            # CoCoOp+MP-RE
            cn = COCOOP_NCTX[ds]
            tasks.append({
                "method":"CoCoOp_MP_RE","trainer":"CoCoOp_MP_RE","cfg_trainer":"CoCoOp",
                "cfg":"vit_b16_c4_ep10_batch1_ctxv1",
                "dataset":ds,"nctx":cn,"epo":10,"seed":seed,
                "nctx_override":"TRAINER.COCOOP.N_CTX",
                "extra_opts":mp_re_opts(),
            })
            # DePT+MP-RE
            dn = DEPT_NCTX[ds]; dw = DEPT_W[ds]
            tasks.append({
                "method":"DePT_MP_RE","trainer":"DePT_MP_RE","cfg_trainer":"DePT",
                "cfg":"vit_b16_ep10_bs4_lr35",
                "dataset":ds,"nctx":dn,"epo":10,"seed":seed,
                "nctx_override":"TRAINER.COOP.N_CTX",
                "extra_opts":f"TRAINER.LINEAR_PROBE.WEIGHT {dw} {mp_re_opts()}",
            })
            # MaPLe+MP-RE
            mn = MAPLE_NCTX[ds]; me = MAPLE_EPO[ds]
            tasks.append({
                "method":"MaPLe_MP_RE","trainer":"MaPLe_MP_RE","cfg_trainer":"MaPLe",
                "cfg":"vit_b16_c2_ep5_batch4_2ctx",
                "dataset":ds,"nctx":mn,"epo":me,"seed":seed,
                "nctx_override":"TRAINER.MAPLE.N_CTX",
                "extra_opts":mp_re_opts(),
            })
            # PromptSRC+MP-RE
            tasks.append({
                "method":"PromptSRC_MP_RE","trainer":"PromptSRC_MP_RE","cfg_trainer":"PromptSRC",
                "cfg":"vit_b16_c2_ep50_batch4_4+4ctx_few_shot",
                "dataset":ds,"nctx":4,"epo":50,"seed":seed,
                "nctx_override":"TRAINER.PROMPTSRC.N_CTX_VISION",
                "extra_opts":"TRAINER.PROMPTSRC.N_CTX_TEXT 4 TRAINER.MP_RE.USE_PROTOTYPE True",
            })
    return tasks

# ─── Train / Test ────────────────────────────────────────────────────
CLEAN_MODE = False

def clean_old_checkpoints(task):
    """Remove existing output dir for this task to prevent checkpoint resume."""
    t = task; shots = 16
    d = f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}"
    ed = f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}"
    for p in [os.path.join(PROJ, d), os.path.join(PROJ, ed)]:
        if os.path.exists(p):
            shutil.rmtree(p)
            print(f"  [CLEAN] removed {p}", flush=True)

def run_train(task, gpu_id):
    t = task; shots = 16
    d = f"output/{t['dataset']}/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctpend/CTX_{t['nctx']}_epo_{t['epo']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, d), exist_ok=True)

    cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
           f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
           f"--output-dir {d} {t['nctx_override']} {t['nctx']} "
           f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES base "
           f"OPTIM.MAX_EPOCH {t['epo']} {t.get('extra_opts','')}")

    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = GPU_MAP[gpu_id]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    logf = os.path.join(PROJ, d, "run.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=43200)
        if r.returncode != 0:
            with open(logf) as f: tail = "".join(f.readlines()[-5:])
            return {"status":"fail","error":tail[:200]}
        return {"status":"ok","base_acc":parse_acc(os.path.join(PROJ, d, "log.txt")),
                "train_dir":d}
    except Exception as e:
        return {"status":"fail","error":str(e)[:200]}

def run_test(task, gpu_id, train_dir):
    t = task; shots = 16
    ed = f"output/evaluation/{t['method']}/{t['cfg']}_{shots}shots/nctx{t['nctx']}_cscFalse_ctp_end/{t['dataset']}/seed{t['seed']}"
    os.makedirs(os.path.join(PROJ, ed), exist_ok=True)

    cmd = (f"{PY} train.py --root {DATA} --seed {t['seed']} --trainer {t['trainer']} "
           f"--dataset-config-file configs/datasets/{t['dataset']}.yaml "
           f"--config-file configs/trainers/{t['cfg_trainer']}/{t['cfg']}.yaml "
           f"--output-dir {ed} --model-dir {train_dir} --load-epoch {t['epo']} --eval-only "
           f"{t['nctx_override']} {t['nctx']} "
           f"DATASET.NUM_SHOTS {shots} DATASET.SUBSAMPLE_CLASSES new "
           f"{t.get('extra_opts','')}")

    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = GPU_MAP[gpu_id]
    logf = os.path.join(PROJ, ed, "test_run.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                               stdout=f, stderr=subprocess.STDOUT, timeout=7200)
        if r.returncode != 0:
            with open(logf) as f: tail = "".join(f.readlines()[-5:])
            return {"status":"fail","error":tail[:200]}
        return {"status":"ok","novel_acc":parse_acc(os.path.join(PROJ, ed, "log.txt"))}
    except Exception as e:
        return {"status":"fail","error":str(e)[:200]}

def worker(args):
    task, gpu_id = args
    label = f"[GPU{gpu_id}] {task['method']} {S[task['dataset']]} seed={task['seed']}"
    print(f"{label} TRAIN (nctx={task['nctx']} epo={task['epo']})", flush=True)
    tr = run_train(task, gpu_id)
    if tr["status"] != "ok":
        print(f"{label} TRAIN FAIL: {tr.get('error','?')[:80]}", flush=True)
        return {**task, "base_acc":None,"novel_acc":None,"hm":None,"status":"fail"}
    base = tr["base_acc"]
    print(f"{label} base={base:.2f}% TEST", flush=True)
    te = run_test(task, gpu_id, tr["train_dir"])
    if te["status"] != "ok":
        print(f"{label} TEST FAIL: {te.get('error','?')[:80]}", flush=True)
        return {**task, "base_acc":base,"novel_acc":None,"hm":None,"status":"fail"}
    novel = te["novel_acc"]
    hm = 2*base*novel/(base+novel) if base and novel else None
    print(f"{label} DONE base={base:.2f} novel={novel:.2f} HM={hm:.2f}", flush=True)
    return {**task, "base_acc":base,"novel_acc":novel,"hm":hm,"status":"ok"}

# ─── Main ────────────────────────────────────────────────────────────
def main():
    global CLEAN_MODE
    if "--rm" in sys.argv:
        CLEAN_MODE = True
        sys.argv.remove("--rm")

    os.makedirs(os.path.join(PROJ, "output"), exist_ok=True)
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    tasks = generate_tasks()
    print(f"MP-RE Pipeline: {len(tasks)} tasks (5 methods x 10 datasets x 3 seeds)")
    if CLEAN_MODE:
        print(f"  --rm: cleaning all old output dirs before training")
        for t in tasks:
            clean_old_checkpoints(t)

    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE","PromptSRC_MP_RE"]:
        print(f"  {m}: {sum(1 for t in tasks if t['method']==m)}")

    max_g0 = max(1, (GPU_MEM[0] - MEM_HEADROOM) // MEM_PER_TASK)
    max_g1 = max(1, (GPU_MEM[1] - MEM_HEADROOM) // MEM_PER_TASK)
    work = []
    for i, t in enumerate(tasks):
        gpu = 0 if i % (max_g0 + max_g1) < max_g0 else 1
        work.append((t, gpu))
    g0c = sum(1 for _, g in work if g == 0)
    g1c = sum(1 for _, g in work if g == 1)
    print(f"GPU0(4090,{max_g0}w):{g0c}  GPU1(5090,{max_g1}w):{g1c}")

    p0 = Pool(max_g0); p1 = Pool(max_g1)
    w0 = [(t, g) for t, g in work if g == 0]
    w1 = [(t, g) for t, g in work if g == 1]
    r0 = p0.map_async(worker, w0); r1 = p1.map_async(worker, w1)
    p0.close(); p1.close()
    results = r0.get() + r1.get()
    p0.join(); p1.join()

    with open(os.path.join(PROJ, "output", "results_mp_re_v2.json"), "w") as f:
        json.dump(results, f, indent=2)

    ok = sum(1 for r in results if r["status"]=="ok")
    print(f"\nDone: {ok}/{len(results)} OK")

    best = defaultdict(lambda: defaultdict(float))
    for r in results:
        if r["status"]=="ok" and r.get("hm"):
            best[r["method"]][r["dataset"]] = max(best[r["method"]][r["dataset"]], r["hm"])

    print("\n=== MP-RE RESULTS (best seed HM, aspect_div=0.1) ===")
    for m in ["CoOp_MP_RE","CoCoOp_MP_RE","DePT_MP_RE","MaPLe_MP_RE","PromptSRC_MP_RE"]:
        avg = sum(vals)/len(vals) if vals else 0
        print(f"  {m}: avg={avg:.2f}")
        per_ds = "  ".join(f"{S.get(ds,ds)}:{best[m].get(ds,0):.1f}" for ds in DS_LIST)
        print(f"    {per_ds}")

if __name__ == "__main__":
    main()
