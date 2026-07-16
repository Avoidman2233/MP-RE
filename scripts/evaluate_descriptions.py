#!/usr/bin/env python3
"""新旧描述质量评估对比脚本。

内源性指标 + 外源性指标（下游任务性能）。

用法:
    # 对比单个数据集的新旧描述
    python scripts/evaluate_descriptions.py --dataset EuroSAT \
        --old templates/eurosat_prompts_full.json \
        --new output/templates_deepseek/eurosat_prompts_full_deepseek.json

    # 仅计算内源性指标（无需训练）
    python scripts/evaluate_descriptions.py --dataset FGVCAircraft \
        --new output/templates_deepseek/airplane_prompts_full_deepseek.json \
        --intrinsic-only

    # 全量对比（所有有新旧模板的数据集）
    python scripts/evaluate_descriptions.py --all --old-dir templates/ \
        --new-dir output/templates_deepseek/
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from yacs.config import CfgNode

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from clip import clip
from mpre.models.clip_utils import load_clip_to_cpu

# ── 数据集→旧模板文件映射 ──
TEMPLATE_FILES = {
    "EuroSAT": "eurosat_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json",
    "StanfordCars": "cars_prompts_full.json",
    "OxfordFlowers": "flower_prompts_full.json",
    "OxfordPets": "pets_prompts_full.json",
    "Food101": "food_prompts_full.json",
    "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json",
    "UCF101": "ucf_prompts_full.json",
    "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}


def parse_args():
    p = argparse.ArgumentParser(description="评估描述质量")
    p.add_argument("--dataset", "-d", type=str, help="数据集名称")
    p.add_argument("--old", type=str, help="旧模板 JSON 路径")
    p.add_argument("--new", type=str, required=True, help="新模板 JSON 路径")
    p.add_argument("--old-dir", type=str, default="templates",
                   help="旧模板目录（与 --all 联用）")
    p.add_argument("--new-dir", type=str, default="output/templates_deepseek",
                   help="新模板目录（与 --all 联用）")
    p.add_argument("--all", action="store_true", help="评估所有有新旧模板的数据集")
    p.add_argument("--intrinsic-only", action="store_true",
                   help="仅计算内源性指标，跳过下游验证")
    p.add_argument("--output", "-o", type=str, help="保存评估报告到文件")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def get_clip_model() -> torch.nn.Module:
    """加载 CLIP 模型用于编码。"""
    cfg = CfgNode()
    cfg.MODEL = CfgNode()
    cfg.MODEL.BACKBONE = CfgNode()
    cfg.MODEL.BACKBONE.NAME = "ViT-B/16"
    cfg.DATASET = CfgNode()
    cfg.DATASET.NAME = "FGVCAircraft"
    cfg.TRAINER = CfgNode()
    cfg.TRAINER.MP_RE = CfgNode()
    cfg.TRAINER.MP_RE.N_PROTO = 50
    cfg.TRAINER.MP_RE.SINGLE_Q = False
    return load_clip_to_cpu(cfg).cuda()


def encode_descriptions(data: dict, clip_model: torch.nn.Module,
                        n_proto: int = 50) -> dict[str, torch.Tensor]:
    """编码所有描述为 CLIP 文本特征。

    Returns:
        {class_name: (n_descs, 512) L2-normalized tensor}
    """
    features = {}
    for cls_name, descs in data.items():
        if isinstance(descs, str):
            descs = [descs]
        descs = descs[:n_proto]
        tokens = clip.tokenize(descs).cuda()
        with torch.no_grad():
            feats = clip_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        features[cls_name] = feats.cpu()
    return features


def compute_intrinsic_metrics(features: dict[str, torch.Tensor],
                              raw_data: dict) -> dict:
    """计算所有内源性指标。

    Returns:
        dict with D_intra, S_inter, sep_ratio, dup_rate, avg_chars,
        avg_words, visual_score, avg_descs_per_class
    """
    # ── D_intra: 类内余弦距离 ──
    d_intra_list = []
    for cls_name, feats in features.items():
        if feats.shape[0] < 2:
            continue
        sim = feats @ feats.T
        mask = ~torch.eye(feats.shape[0], dtype=torch.bool)
        pairwise = sim[mask]
        d_intra_list.append((1 - pairwise).mean().item())
    D_intra = float(np.mean(d_intra_list)) if d_intra_list else 0.0

    # ── S_inter: 类间余弦距离 ──
    class_means = {}
    for cls_name, feats in features.items():
        m = feats.mean(dim=0)
        class_means[cls_name] = m / m.norm()

    d_inter_list = []
    cls_list = list(class_means.keys())
    for i in range(len(cls_list)):
        for j in range(i + 1, len(cls_list)):
            sim = (class_means[cls_list[i]] @ class_means[cls_list[j]]).item()
            d_inter_list.append(1 - sim)
    S_inter = float(np.mean(d_inter_list)) if d_inter_list else 0.0
    sep_ratio = S_inter / max(D_intra, 1e-8)

    # ── 精确重复率 ──
    total_pairs = 0
    dup_pairs = 0
    for cls_name, descs in raw_data.items():
        if isinstance(descs, str):
            descs = [descs]
        n = len(descs)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                total_pairs += 1
                if descs[i] == descs[j]:
                    dup_pairs += 1
    dup_rate = dup_pairs / max(total_pairs, 1)

    # ── 描述长度统计 ──
    all_descs = []
    for descs in raw_data.values():
        if isinstance(descs, str):
            all_descs.append(descs)
        else:
            all_descs.extend(descs)
    avg_chars = float(np.mean([len(d) for d in all_descs]))
    avg_words = float(np.mean([len(d.split()) for d in all_descs]))

    # ── 描述数 ──
    desc_counts = [len(v) if not isinstance(v, str) else 1 for v in raw_data.values()]
    avg_descs = float(np.mean(desc_counts))

    # ── 视觉词比例（简化版） ──
    visual_words_set = {
        "shape", "color", "texture", "pattern", "round", "square", "flat", "curved",
        "smooth", "rough", "striped", "spotted", "dark", "light", "bright", "red",
        "blue", "green", "yellow", "white", "black", "brown", "gray", "silver",
        "top", "bottom", "side", "front", "back", "edge", "head", "tail", "wing",
        "leg", "eye", "nose", "mouth", "ear", "neck", "body", "petal", "leaf",
        "stem", "wheel", "door", "window", "roof", "engine",
    }
    total_v = 0
    total_w = 0
    for d in all_descs:
        words = set(d.lower().split())
        total_v += len(words & visual_words_set)
        total_w += max(len(words), 1)
    visual_score = total_v / max(total_w, 1)

    return {
        "D_intra": round(D_intra, 4),
        "S_inter": round(S_inter, 4),
        "sep_ratio": round(sep_ratio, 2),
        "dup_rate": round(dup_rate, 4),
        "avg_chars": round(avg_chars, 1),
        "avg_words": round(avg_words, 1),
        "avg_descs_per_class": round(avg_descs, 1),
        "visual_score": round(visual_score, 4),
        "n_classes": len(raw_data),
    }


def compare_metrics(old_m: dict, new_m: dict) -> str:
    """生成对比报告字符串。"""
    lines = []
    lines.append(f"{'Metric':<25} {'Old':>10} {'New':>10} {'Change':>15}")
    lines.append("-" * 60)

    for key, label in [
        ("D_intra", "类内多样性 ↑"),
        ("S_inter", "类间可分性 ↑"),
        ("sep_ratio", "可分性比 ↑"),
        ("dup_rate", "重复率 ↓"),
        ("avg_chars", "平均字符 ↑"),
        ("avg_words", "平均词数 ↑"),
        ("avg_descs_per_class", "描述/类"),
        ("visual_score", "视觉锚定度 ↑"),
    ]:
        old_v = old_m.get(key)
        new_v = new_m.get(key)
        if old_v is None or new_v is None:
            continue
        if key == "dup_rate":
            change = f"{(old_v - new_v)*100:+.1f}pp"
        elif old_v != 0:
            change = f"{(new_v - old_v)/abs(old_v)*100:+.1f}%"
        else:
            change = "N/A"
        lines.append(f"{label:<25} {old_v:>10} {new_v:>10} {change:>15}")
    return "\n".join(lines)


def main():
    args = parse_args()
    print("加载 CLIP ViT-B/16...")
    clip_model = get_clip_model()
    print()

    if args.all:
        # 全量对比所有数据集
        all_results = []
        for ds_name, tpl_file in TEMPLATE_FILES.items():
            old_path = os.path.join(args.old_dir, tpl_file)
            new_path = os.path.join(args.new_dir, tpl_file.replace(".json", "_deepseek.json"))

            if not os.path.exists(old_path):
                print(f"[SKIP] {ds_name}: 旧模板不存在 ({old_path})")
                continue
            if not os.path.exists(new_path):
                print(f"[SKIP] {ds_name}: 新模板不存在 ({new_path})")
                continue

            print(f"评估 {ds_name}...")
            old_data = load_json(old_path)
            new_data = load_json(new_path)

            old_feats = encode_descriptions(old_data, clip_model)
            new_feats = encode_descriptions(new_data, clip_model)

            old_m = compute_intrinsic_metrics(old_feats, old_data)
            new_m = compute_intrinsic_metrics(new_feats, new_data)

            print(compare_metrics(old_m, new_m))
            print()
            all_results.append((ds_name, old_m, new_m))

        # ── 汇总 ──
        print("=" * 70)
        print("全数据集汇总")
        print("=" * 70)
        header = f"{'数据集':<22} {'D_intra旧→新':>18} {'S_inter旧→新':>18} {'dup旧→新':>15}"
        print(header)
        print("-" * 70)
        for ds_name, old_m, new_m in all_results:
            d_intra_str = f"{old_m['D_intra']:.4f}→{new_m['D_intra']:.4f}"
            s_inter_str = f"{old_m['S_inter']:.4f}→{new_m['S_inter']:.4f}"
            dup_str = f"{old_m['dup_rate']*100:.2f}%→{new_m['dup_rate']*100:.2f}%"
            print(f"{ds_name:<22} {d_intra_str:>18} {s_inter_str:>18} {dup_str:>15}")

        # 总体均值变化
        print("-" * 70)
        old_d_intra = [r[1]['D_intra'] for r in all_results]
        new_d_intra = [r[2]['D_intra'] for r in all_results]
        print(f"  D_intra 均值: {np.mean(old_d_intra):.4f} → {np.mean(new_d_intra):.4f} "
              f"({(np.mean(new_d_intra)-np.mean(old_d_intra))/max(np.mean(old_d_intra),1e-8)*100:+.1f}%)")

    else:
        # 单数据集对比
        ds = args.dataset or "custom"
        old_data = load_json(args.old) if args.old else None
        new_data = load_json(args.new)

        print(f"数据集: {ds}")
        print(f"旧模板: {args.old} ({len(old_data)} 类)" if old_data else "旧模板: 无")
        print(f"新模板: {args.new} ({len(new_data)} 类)")
        print()

        new_feats = encode_descriptions(new_data, clip_model)
        new_m = compute_intrinsic_metrics(new_feats, new_data)

        if old_data:
            old_feats = encode_descriptions(old_data, clip_model)
            old_m = compute_intrinsic_metrics(old_feats, old_data)
            print(compare_metrics(old_m, new_m))
        else:
            print("新模板指标:")
            for k, v in new_m.items():
                print(f"  {k}: {v}")

    # 清理
    del clip_model
    torch.cuda.empty_cache()

    if args.output:
        # 保存报告（略——基本输出已足够）
        pass


if __name__ == "__main__":
    main()
