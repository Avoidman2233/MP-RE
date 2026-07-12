#!/usr/bin/env python3
"""
Loss validation: CoOp_MP_RE × Caltech101 × 3 seeds × 100 epochs × 2 configs.
Runs on GPU 1 (5090, 32GB) with 3 parallel workers.

Configs compared:
  old: INFONCE=0.1 DIV=abs_cos (parsed from existing output/caltech101/)
  new: INFONCE=0.5 DIV=proto_lvl (fresh run, 3 seeds parallel)

Output: output/loss_validation/results.json
"""
import subprocess, os, sys, json, re, time
from multiprocessing import Pool

DATA = "/home/lxr/Desktop/LVLM/DATA"
PROJ = "/home/lxr/Desktop/LVLM/MP-RE"
PY   = "/home/lxr/miniconda3/envs/atprompt/bin/python"

DATASET = "caltech101"
METHOD = "CoOp_MP_RE"
TRAINER = "CoOp_MP_RE"
CFG_TRAINER = "CoOp"
CFG_FILE = "configs/trainers/CoOp/vit_b16.yaml"
DS_CFG = f"configs/datasets/{DATASET}.yaml"
N_CTX = 2
EPOCHS = 100
SHOTS = 16

GPU = "1"  # 5090

BASE_MP_RE = "TRAINER.MP_RE.USE_PROTOTYPE True TRAINER.MP_RE.N_ASPECTS 4 TRAINER.MP_RE.N_PROTO 20"

COOP_BASE = "TRAINER.COOP.CSC False TRAINER.COOP.CLASS_TOKEN_POSITION end"

CONFIGS = {
    "old": {
        "desc": "INFONCE=0.1_DIV=abs_cos",
    },
    "new": {
        "desc": "INFONCE=0.5_DIV=proto_lvl",
        "extra_opts": f"TRAINER.MP_RE.INFONCE_WEIGHT 0.5 TRAINER.MP_RE.DIV_TYPE proto_lvl {BASE_MP_RE}",
    },
}

# Existing old-config output paths
OLD_OUTPUT = f"output/{DATASET}/{METHOD}/vit_b16_16shots/nctx2_cscFalse_ctpend/CTX_2_epo_100"


def parse_epoch_data_from_log(log_path):
    """Parse per-epoch loss from Dassl batch-level log.txt.

    Log format: 'epoch [N/M] batch [B/T] ... loss X (run_avg) ce Y (run_avg) ...'
    Uses the running-average (parens) from the last batch of each epoch.
    """
    pattern = re.compile(
        r'epoch \[(\d+)/\d+\].*?'
        r'loss\s+[\d.]+\s+\(([\d.]+)\).*?'
        r'ce\s+[\d.]+\s+\(([\d.]+)\)'
    )
    nce_pattern = re.compile(r'nce\s+[\d.]+\s+\(([\d.]+)\)')
    div_pattern = re.compile(r'div\s+[\d.]+\s+\(([\d.]+)\)')

    epochs = {}
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if m:
                ep = int(m.group(1))
                epochs[ep] = {
                    "epoch": ep,
                    "loss": float(m.group(2)),
                    "ce": float(m.group(3)),
                }
                nm = nce_pattern.search(line)
                if nm:
                    epochs[ep]["nce"] = float(nm.group(1))
                dm = div_pattern.search(line)
                if dm:
                    epochs[ep]["div"] = float(dm.group(1))
    return sorted(epochs.values(), key=lambda x: x["epoch"])


def parse_loss_json(json_path):
    """Load structured loss_per_epoch.json."""
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    return None


def parse_accuracy(log_path):
    """Extract accuracy from log.txt."""
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        for line in f:
            m = re.search(r'\*\s*accuracy:\s+([\d.]+)%', line)
            if m:
                return float(m.group(1))
    return None


def run_eval(seed, train_dir, eval_dir, config_key):
    """Run novel-class evaluation."""
    os.makedirs(os.path.join(PROJ, eval_dir), exist_ok=True)
    extra = CONFIGS[config_key].get("extra_opts", BASE_MP_RE)

    cmd = (
        f"{PY} train.py --root {DATA} --seed {seed} --trainer {TRAINER} "
        f"--dataset-config-file {DS_CFG} --config-file {CFG_FILE} "
        f"--output-dir {eval_dir} --model-dir {train_dir} --load-epoch {EPOCHS} --eval-only "
        f"TRAINER.COOP.N_CTX {N_CTX} "
        f"DATASET.NUM_SHOTS {SHOTS} DATASET.SUBSAMPLE_CLASSES new "
        f"{COOP_BASE} {extra}"
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    logf = os.path.join(PROJ, eval_dir, "test_run.log")
    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                             stdout=f, stderr=subprocess.STDOUT, timeout=3600)
        return parse_accuracy(logf)
    except Exception as e:
        print(f"  Eval error seed={seed}: {e}", flush=True)
        return None


def _parse_eval_stdout(text):
    m = re.search(r'\*\s*accuracy:\s+([\d.]+)%', text)
    return float(m.group(1)) if m else None


def worker(seed):
    """Train CoOp_MP_RE (new config) × 1 seed on GPU1."""
    out_dir = f"output/loss_validation/caltech101/INFONCE0.5_protolvl/seed{seed}"
    os.makedirs(os.path.join(PROJ, out_dir), exist_ok=True)

    extra = CONFIGS["new"]["extra_opts"]
    cmd = (
        f"{PY} train.py --root {DATA} --seed {seed} --trainer {TRAINER} "
        f"--dataset-config-file {DS_CFG} --config-file {CFG_FILE} "
        f"--output-dir {out_dir} "
        f"TRAINER.COOP.N_CTX {N_CTX} "
        f"DATASET.NUM_SHOTS {SHOTS} DATASET.SUBSAMPLE_CLASSES base "
        f"OPTIM.MAX_EPOCH {EPOCHS} "
        f"{COOP_BASE} {extra}"
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    logf = os.path.join(PROJ, out_dir, "run.log")
    label = f"[seed={seed}]"
    print(f"{label} Starting training ...", flush=True)

    try:
        with open(logf, "w") as f:
            r = subprocess.run(cmd, shell=True, cwd=PROJ, env=env,
                             stdout=f, stderr=subprocess.STDOUT, timeout=43200)
        if r.returncode != 0:
            with open(logf) as f:
                tail = "".join(f.readlines()[-10:])
            return {"seed": seed, "status": "fail", "error": tail[:300]}
    except Exception as e:
        return {"seed": seed, "status": "fail", "error": str(e)[:300]}

    # Parse training accuracy
    log_path = os.path.join(PROJ, out_dir, "log.txt")
    base_acc = parse_accuracy(log_path)

    # Load epoch data
    json_path = os.path.join(PROJ, out_dir, "loss_per_epoch.json")
    epoch_data = parse_loss_json(json_path)
    if epoch_data is None:
        epoch_data = parse_epoch_data_from_log(log_path)

    # Run novel eval
    eval_dir = f"output/loss_validation/caltech101/INFONCE0.5_protolvl/seed{seed}_eval"
    novel_acc = run_eval(seed, out_dir, eval_dir, "new")

    hm = round(2 * base_acc * novel_acc / (base_acc + novel_acc), 2) if base_acc and novel_acc else None

    print(f"[seed={seed}] DONE base={base_acc} novel={novel_acc} HM={hm} epochs={len(epoch_data) if epoch_data else 0}", flush=True)

    return {
        "seed": seed,
        "status": "ok",
        "base_acc": base_acc,
        "novel_acc": novel_acc,
        "hm": hm,
        "epochs": epoch_data if epoch_data else [],
        "output_dir": out_dir,
    }


def collect_old_config_results():
    """Parse existing old-config results for 3 seeds."""
    results = {}
    for seed in [1, 2, 3]:
        log_path = os.path.join(PROJ, OLD_OUTPUT, f"seed{seed}", "log.txt")

        if not os.path.exists(log_path):
            print(f"  WARNING: old config seed{seed} log not found at {log_path}")
            results[f"seed{seed}"] = {"seed": seed, "status": "missing"}
            continue

        base_acc = parse_accuracy(log_path)
        epoch_data = parse_epoch_data_from_log(log_path)

        # Novel eval log
        eval_log = os.path.join(
            PROJ, "output/evaluation", METHOD,
            "vit_b16_16shots/nctx2_cscFalse_ctp_end",
            DATASET, f"seed{seed}", "test_run.log"
        )
        novel_acc = parse_accuracy(eval_log)

        hm = round(2 * base_acc * novel_acc / (base_acc + novel_acc), 2) if base_acc and novel_acc else None

        results[f"seed{seed}"] = {
            "seed": seed,
            "status": "ok",
            "base_acc": base_acc,
            "novel_acc": novel_acc,
            "hm": hm,
            "epochs": epoch_data,
            "output_dir": f"{OLD_OUTPUT}/seed{seed}",
        }
        print(f"  old seed={seed}: base={base_acc} novel={novel_acc} HM={hm} epochs={len(epoch_data)}")

    return results


def main():
    os.makedirs(os.path.join(PROJ, "output", "loss_validation"), exist_ok=True)

    print("=" * 60)
    print("LOSS VALIDATION: CoOp_MP_RE × Caltech101 × 3 seeds × 100 epochs")
    print("=" * 60)

    # ── New config: training (3 seeds parallel on GPU1) ──
    print("\n── Running NEW config (INFONCE=0.5, DIV=proto_lvl) ──")

    with Pool(3) as pool:
        new_results_list = pool.map(worker, [1, 2, 3])

    new_results = {f"seed{r['seed']}": r for r in new_results_list}
    for s in [1, 2, 3]:
        r = new_results.get(f"seed{s}", {})
        acc = r.get("base_acc", "FAIL")
        hm = r.get("hm", "?")
        status = r.get("status", "?")
        print(f"  NEW seed={s}: status={status} base={acc} HM={hm}")

    # ── Old config: parse existing data ──
    print("\n── Parsing OLD config (INFONCE=0.1, DIV=abs_cos) ──")
    old_results = collect_old_config_results()

    # ── Combine and save ──
    results = {
        "experiment": "loss_validation",
        "dataset": DATASET,
        "method": METHOD,
        "epochs": EPOCHS,
        "configs": {
            "old": {"desc": CONFIGS["old"]["desc"], "seeds": old_results},
            "new": {"desc": CONFIGS["new"]["desc"], "seeds": new_results},
        },
    }

    out_path = os.path.join(PROJ, "output", "loss_validation", "results.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nResults saved to {out_path}")

    # Quick summary
    for ck in ["old", "new"]:
        seeds_data = results["configs"][ck]["seeds"]
        hms = [sd["hm"] for sd in seeds_data.values() if sd.get("hm")]
        bases = [sd["base_acc"] for sd in seeds_data.values() if sd.get("base_acc")]
        novels = [sd["novel_acc"] for sd in seeds_data.values() if sd.get("novel_acc")]
        if hms:
            print(f"  {ck}: base={sum(bases)/len(bases):.1f} novel={sum(novels)/len(novels):.1f} HM={sum(hms)/len(hms):.2f} (avg of {len(hms)} seeds)")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
