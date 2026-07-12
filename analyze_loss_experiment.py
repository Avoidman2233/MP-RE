#!/usr/bin/env python3
"""
Analyze loss validation experiment results.
Reads output/loss_validation/results.json, generates plots and tables.

Plots:
  1. loss_curves.png: 2×2 panel (loss, ce, nce, div) old vs new, mean±std
  2. nce_ce_ratio.png: nce/ce ratio over epochs
  3. div_evolution.png: div loss curve + histogram

Also prints accuracy comparison table.
"""
import json, os, sys
import numpy as np

RESULT_PATH = "output/loss_validation/results.json"
PLOT_DIR = "output/loss_validation/plots"

# Try imports with graceful fallback
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not available — skipping plots")


def load_results(path):
    with open(path) as f:
        return json.load(f)


def aggregate_seeds(seeds_dict):
    """Aggregate epoch data across seeds: epoch → {metric: [values]}."""
    epoch_data = {}
    for seed_key, seed_data in seeds_dict.items():
        if seed_data.get("status") != "ok":
            continue
        for ep in seed_data.get("epochs", []):
            e = ep["epoch"]
            if e not in epoch_data:
                epoch_data[e] = {}
            for k in ("loss", "ce", "nce", "div"):
                if k in ep and ep[k] is not None:
                    epoch_data[e].setdefault(k, []).append(ep[k])

    result = {"epochs": sorted(epoch_data.keys())}
    for k in ("loss", "ce", "nce", "div"):
        means, stds = [], []
        for e in result["epochs"]:
            vals = epoch_data[e].get(k, [])
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            else:
                means.append(None)
                stds.append(None)
        result[k] = {"mean": means, "std": stds}
    return result


def plot_loss_curves(results):
    """4-panel loss curves: old vs new."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = [("loss", "Total Loss"), ("ce", "CE Loss"), ("nce", "InfoNCE Loss"), ("div", "Diversity Loss")]
    colors = {"old": "#3498db", "new": "#e74c3c"}
    labels = {"old": "INFONCE=0.1 DIV=abs_cos", "new": "INFONCE=0.5 DIV=proto_lvl"}

    for idx, (metric, title) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        for ck in ("old", "new"):
            if ck not in results:
                continue
            agg = results[ck]
            ep = agg["epochs"]
            m = agg[metric]["mean"]
            s = agg[metric]["std"]
            if not m or all(v is None for v in m):
                continue
            valid = [(i, mv, sv) for i, (mv, sv) in enumerate(zip(m, s)) if mv is not None]
            if not valid:
                continue
            ix = [ep[v[0]] for v in valid]
            mv = [v[1] for v in valid]
            sv = [v[2] for v in valid]
            ax.plot(ix, mv, label=labels[ck], color=colors[ck], linewidth=1.5)
            ax.fill_between(ix, [a-b for a,b in zip(mv,sv)], [a+b for a,b in zip(mv,sv)],
                           alpha=0.15, color=colors[ck])

        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "loss_curves.png"), dpi=150)
    plt.close()
    print(f"  Saved {PLOT_DIR}/loss_curves.png")


def plot_nce_evolution(results):
    """NCE and NCE/CE ratio evolution."""
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"old": "#3498db", "new": "#e74c3c"}
    labels = {"old": "INFONCE=0.1", "new": "INFONCE=0.5"}

    # Left: NCE absolute values
    ax = axes[0]
    for ck in ("old", "new"):
        if ck not in results:
            continue
        agg = results[ck]
        ep = agg["epochs"]
        nce = agg["nce"]["mean"]
        nce_std = agg["nce"]["std"]
        valid = [(i, v, s) for i, (v, s) in enumerate(zip(nce, nce_std)) if v is not None]
        if valid:
            ix = [ep[v[0]] for v in valid]
            ax.plot(ix, [v[1] for v in valid], label=labels[ck], color=colors[ck], linewidth=1.5)
            ax.fill_between(ix, [v[1]-v[2] for v in valid], [v[1]+v[2] for v in valid],
                           alpha=0.15, color=colors[ck])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("InfoNCE Loss")
    ax.set_title("InfoNCE Loss Absolute Value")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: NCE/CE ratio
    ax = axes[1]
    for ck in ("old", "new"):
        if ck not in results:
            continue
        agg = results[ck]
        ep = agg["epochs"]
        nce_m = agg["nce"]["mean"]
        ce_m = agg["ce"]["mean"]
        ratios = [n/c if (n and c and c > 0.001) else None for n, c in zip(nce_m, ce_m)]
        valid = [(i, r) for i, r in enumerate(ratios) if r is not None]
        if valid:
            ax.plot([ep[v[0]] for v in valid], [v[1] for v in valid],
                    label=labels[ck], color=colors[ck], linewidth=1.5)

    # Reference lines
    ax.axhline(y=0.5, color="#e74c3c", linestyle="--", alpha=0.5, label="weight=0.5 target")
    ax.axhline(y=0.1, color="#3498db", linestyle="--", alpha=0.5, label="weight=0.1 target")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("nce / ce")
    ax.set_title("InfoNCE / CE Ratio")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "nce_evolution.png"), dpi=150)
    plt.close()
    print(f"  Saved {PLOT_DIR}/nce_evolution.png")


def plot_div_analysis(results):
    """Diversity loss: evolution + histogram."""
    if not HAS_MPL:
        return

    colors = {"old": "#3498db", "new": "#e74c3c"}
    labels = {"old": "abs_cos (broken)", "new": "proto_lvl"}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: div evolution
    ax = axes[0]
    for ck in ("old", "new"):
        if ck not in results:
            continue
        agg = results[ck]
        ep = agg["epochs"]
        d = agg["div"]["mean"]
        ds = agg["div"]["std"]
        valid = [(i, v, s) for i, (v, s) in enumerate(zip(d, ds)) if v is not None]
        if valid:
            ix = [ep[v[0]] for v in valid]
            ax.plot(ix, [v[1] for v in valid], label=labels[ck], color=colors[ck], linewidth=1.5)
            ax.fill_between(ix, [v[1]-v[2] for v in valid], [v[1]+v[2] for v in valid],
                           alpha=0.15, color=colors[ck])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Diversity Loss")
    ax.set_title("Diversity Loss Evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: div value distribution across epochs
    ax = axes[1]
    for ck in ("old", "new"):
        if ck not in results:
            continue
        agg = results[ck]
        d = [v for v in agg["div"]["mean"] if v is not None]
        if d:
            ax.hist(d, bins=min(20, len(d)//5+1), alpha=0.5, label=labels[ck], color=colors[ck])

    ax.set_xlabel("Diversity Loss (per-epoch avg)")
    ax.set_ylabel("Frequency")
    ax.set_title("Div Loss Distribution across Epochs")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "div_analysis.png"), dpi=150)
    plt.close()
    print(f"  Saved {PLOT_DIR}/div_analysis.png")


def print_accuracy_table(results):
    """Final accuracy comparison."""
    print("\n" + "=" * 70)
    print("ACCURACY COMPARISON: CoOp_MP_RE × Caltech101 × 3 seeds × 100 epochs")
    print("=" * 70)
    print(f"{'Config':<35s} {'Base':>9s} {'Novel':>9s} {'HM':>9s}")
    print("-" * 70)

    for ck in ("old", "new"):
        cfg = results["configs"][ck]
        seeds_data = cfg["seeds"]
        bases = [s["base_acc"] for s in seeds_data.values() if s.get("base_acc")]
        novels = [s["novel_acc"] for s in seeds_data.values() if s.get("novel_acc")]
        hms = [s["hm"] for s in seeds_data.values() if s.get("hm")]

        if bases:
            bm, bs = np.mean(bases), np.std(bases, ddof=1) if len(bases)>1 else 0
            nm, ns = np.mean(novels), np.std(novels, ddof=1) if len(novels)>1 else 0
            hm_m, hm_s = np.mean(hms), np.std(hms, ddof=1) if len(hms)>1 else 0
            print(f"{cfg['desc']:<35s} {bm:>7.2f}±{bs:.2f} {nm:>7.2f}±{ns:.2f} {hm_m:>7.2f}±{hm_s:.2f}")

    print("-" * 70)

    # Per-seed detail
    print(f"\n{'Per-seed detail':<35s} {'Base':>9s} {'Novel':>9s} {'HM':>9s}")
    print("-" * 70)
    for ck in ("old", "new"):
        cfg = results["configs"][ck]
        for seed_key in sorted(cfg["seeds"].keys()):
            s = cfg["seeds"][seed_key]
            label = f"  {cfg['desc']} seed={s['seed']}"
            print(f"{label:<35s} {s.get('base_acc','?'):>9} {s.get('novel_acc','?'):>9} {s.get('hm','?'):>9}")


def print_loss_summary(aggregated, results):
    """Summarize loss behavior."""
    print("\n" + "=" * 70)
    print("LOSS SUMMARY (epoch 1 vs final, 3-seed avg)")
    print("=" * 70)

    for ck in ("old", "new"):
        if ck not in aggregated:
            continue
        agg = aggregated[ck]
        desc = results["configs"][ck]["desc"]
        print(f"\n{desc}:")
        ep = agg["epochs"]
        if not ep:
            print("  No epoch data")
            continue
        first, last = ep[0], ep[-1]
        for k in ("loss", "ce", "nce", "div"):
            m = agg[k]["mean"]
            if m and m[0] is not None and m[-1] is not None:
                delta = m[-1] - m[0]
                trend = "↓" if delta < 0 else "↑"
                print(f"  {k:>6s}: {m[0]:.4f} → {m[-1]:.4f}  Δ={delta:+.4f} {trend}")
            else:
                print(f"  {k:>6s}: no data")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    if not os.path.exists(RESULT_PATH):
        print(f"ERROR: {RESULT_PATH} not found. Run run_loss_validation.py first.")
        sys.exit(1)

    results = load_results(RESULT_PATH)

    # Aggregate across seeds for each config
    aggregated = {}
    for ck in ("old", "new"):
        if ck in results["configs"]:
            aggregated[ck] = aggregate_seeds(results["configs"][ck]["seeds"])

    # Print tables
    print_accuracy_table(results)
    print_loss_summary(aggregated, results)

    # Generate plots
    if HAS_MPL:
        print("\nGenerating plots ...")
        plot_loss_curves(aggregated)
        plot_nce_evolution(aggregated)
        plot_div_analysis(aggregated)
        print(f"\nPlots saved to {PLOT_DIR}/")
    else:
        print("\nmatplotlib not installed — pip install matplotlib for plots")

    print("Done.")


if __name__ == "__main__":
    main()
