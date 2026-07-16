#!/usr/bin/env python3
"""分析现有GPT描述模板的质量，输出定量报告。

用法:
    python scripts/analyze_templates.py                          # 分析所有数据集
    python scripts/analyze_templates.py --dataset FGVCAircraft   # 分析单个数据集
    python scripts/analyze_templates.py --compare old.json new.json  # 对比两套模板

输出指标:
    - D_intra:  类内描述多样性（余弦距离均值）
    - S_inter:  类间原型可分性（类中心余弦距离均值）
    - dup_rate: 精确重复率
    - avg_len:  平均描述长度（字符/词/CLIP token）
    - V_score:  视觉词占比
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# 将项目根添加到 path
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from clip import clip
from mpre.models.clip_utils import load_clip_to_cpu

# ── 数据集 → 模板文件映射 ──
TEMPLATE_FILES = {
    "OxfordPets": "pets_prompts_full.json",
    "OxfordFlowers": "flower_prompts_full.json",
    "FGVCAircraft": "airplane_prompts_full.json",
    "StanfordCars": "cars_prompts_full.json",
    "Food101": "food_prompts_full.json",
    "SUN397": "sun_prompts_full.json",
    "DescribableTextures": "texture_prompts_full.json",
    "EuroSAT": "eurosat_prompts_full.json",
    "UCF101": "ucf_prompts_full.json",
    "Caltech101": "cal_prompts_full.json",
    "ImageNet": "imagenet_prompts_full.json",
}

# ── 视觉相关词汇（用于 V_score 计算）──
VISUAL_WORDS = {
    # 颜色
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black",
    "white", "gray", "grey", "silver", "gold", "golden", "beige", "cream", "tan",
    "violet", "indigo", "crimson", "navy", "teal", "maroon", "olive", "amber",
    "dark", "light", "bright", "pale", "deep", "vivid", "dull", "muted",
    "colorful", "colorless", "monochrome", "metallic", "glossy", "matte", "shiny",
    "striped", "spotted", "dotted", "mottled", "speckled", "patterned",
    # 形状
    "round", "circular", "oval", "elliptical", "square", "rectangular", "triangular",
    "curved", "straight", "flat", "pointed", "sharp", "blunt", "angular", "tapered",
    "cylindrical", "spherical", "conical", "elongated", "symmetric", "asymmetric",
    "shape", "shaped", "form", "silhouette", "outline", "contour",
    # 纹理
    "smooth", "rough", "bumpy", "textured", "grainy", "wrinkled", "creased",
    "furry", "hairy", "fuzzy", "feathery", "scaly", "slick", "slimy",
    "velvety", "silky", "leathery", "woody", "metallic", "glassy",
    # 空间关系
    "top", "bottom", "side", "front", "back", "left", "right", "center",
    "above", "below", "behind", "beside", "next", "surrounding", "adjacent",
    "upper", "lower", "inner", "outer", "middle", "edge",
    # 部件
    "head", "tail", "wing", "leg", "arm", "eye", "nose", "mouth", "ear", "neck",
    "body", "wheel", "door", "window", "roof", "handle", "blade", "tip", "base",
    "stem", "leaf", "petal", "flower", "branch", "trunk", "root", "fin", "engine",
    "fuselage", "cockpit", "landing gear", "propeller", "grille", "headlight",
    # 描述动作/姿态
    "standing", "sitting", "flying", "swimming", "running", "walking", "resting",
    "hanging", "floating", "parked", "displayed", "visible", "shown",
}

# ── 生成伪影模式 ──
ARTIFACT_PATTERNS = [
    "Here are", "Sure", "Certainly", "I'll generate", "following descriptions",
    "descriptions:", "Let me", "I hope", "I can't", "I cannot", "I don't",
    "As an AI", "As a language model", "5 descriptions", "five descriptions",
]


def parse_args():
    p = argparse.ArgumentParser(description="分析GPT描述模板质量")
    p.add_argument("--dataset", "-d", type=str, default=None,
                   help="仅分析指定数据集")
    p.add_argument("--compare", nargs=2, default=None, metavar=("OLD", "NEW"),
                   help="对比两套模板 JSON 文件")
    p.add_argument("--templates-dir", type=str, default=None,
                   help="模板目录路径（默认: templates/）")
    p.add_argument("--output", "-o", type=str, default=None,
                   help="输出报告到文件")
    p.add_argument("--data-root", type=str, default="/home/lxr/Desktop/LVLM/DATA",
                   help="数据根目录")
    return p.parse_args()


def load_template(filepath):
    """加载单个模板JSON文件。"""
    with open(filepath, "r") as f:
        data = json.load(f)
    return data


def estimate_clip_tokens(text, tokenizer):
    """估算一段文本的CLIP token数。"""
    try:
        tokens = clip.tokenize([text])
        # 统计非零token数（排除padding）
        n_tokens = (tokens[0] != 0).sum().item()
        return n_tokens
    except Exception:
        return len(text.split()) + 2  # fallback: ~word count + SOS/EOS


def compute_visual_score(descriptions):
    """计算一批描述的视觉锚定度 V_score。

    返回: float — 视觉内容词占总内容词的比例。
    """
    import re
    total_visual = 0
    total_words = 0
    for desc in descriptions:
        desc_lower = desc.lower()
        # 分割为单词（简单处理）
        words = set(re.findall(r'[a-z]+', desc_lower))
        content_words = {w for w in words if len(w) > 2}  # 排除短词/停用词
        visual_count = len(content_words & VISUAL_WORDS)
        total_visual += visual_count
        total_words += max(len(content_words), 1)
    return total_visual / max(total_words, 1)


def compute_metrics(data, clip_model=None, tokenizer_available=True):
    """计算单个模板文件的所有内源性指标。

    Args:
        data: dict — {class_name: [desc1, desc2, ...]} 或 {class_name: "single_long_description"}
        clip_model: CLIP模型（用于编码）
        tokenizer_available: 是否可用tokenizer

    Returns:
        dict: 包含所有指标的字典
    """
    classes = list(data.keys())
    n_classes = len(classes)

    # 收集每类的描述列表
    class_descs = {}
    for cls_name, descs in data.items():
        if isinstance(descs, str):
            descs = [descs]  # 处理单字符串格式
        class_descs[cls_name] = descs

    # ── 基础统计 ──
    desc_counts = [len(v) for v in class_descs.values()]
    all_descs_flat = [d for v in class_descs.values() for d in v]

    total_desc_chars = sum(len(d) for d in all_descs_flat)
    total_desc_words = sum(len(d.split()) for d in all_descs_flat)
    avg_chars = total_desc_chars / max(len(all_descs_flat), 1)
    avg_words = total_desc_words / max(len(all_descs_flat), 1)

    # ── 精确重复率 ──
    total_pairs = 0
    dup_pairs = 0
    dup_details = []  # 记录重复最严重的类
    for cls_name, descs in class_descs.items():
        n = len(descs)
        if n < 2:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                total_pairs += 1
                if descs[i] == descs[j]:
                    dup_pairs += 1
    dup_rate = dup_pairs / max(total_pairs, 1)
    if total_pairs > 0:
        for cls_name, descs in class_descs.items():
            n = len(descs)
            if n < 2:
                continue
            cls_dup = sum(1 for i in range(n) for j in range(i+1, n) if descs[i] == descs[j])
            cls_total = n * (n - 1) // 2
            if cls_total > 0 and cls_dup / cls_total > 0.05:
                dup_details.append((cls_name, cls_dup / cls_total, cls_dup))

    dup_details.sort(key=lambda x: -x[1])

    # ── 伪影检出 ──
    artifact_count = 0
    artifact_examples = []
    for desc in all_descs_flat:
        for pattern in ARTIFACT_PATTERNS:
            if pattern.lower() in desc.lower():
                artifact_count += 1
                if len(artifact_examples) < 10:
                    artifact_examples.append((pattern, desc[:120]))
                break

    # ── CLIP 编码（如果需要编码）──
    if clip_model is not None:
        try:
            class_features = {}  # {cls_name: (n_descs, dim) tensor}
            for cls_name, descs in class_descs.items():
                tokens = clip.tokenize(descs).cuda()
                with torch.no_grad():
                    feats = clip_model.encode_text(tokens)
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                class_features[cls_name] = feats.cpu()

            # 类内多样性 D_intra
            d_intra_per_class = []
            for cls_name, feats in class_features.items():
                if feats.shape[0] < 2:
                    continue
                sim_matrix = feats @ feats.T  # (n, n) 余弦相似度
                # 排除对角线
                mask = ~torch.eye(feats.shape[0], dtype=torch.bool)
                pairwise_sim = sim_matrix[mask]
                d_intra = (1 - pairwise_sim).mean().item()
                d_intra_per_class.append(d_intra)
            D_intra = float(np.mean(d_intra_per_class)) if d_intra_per_class else 0.0

            # 类间可分性 S_inter
            class_means = {}
            for cls_name, feats in class_features.items():
                class_means[cls_name] = feats.mean(dim=0)
                class_means[cls_name] = class_means[cls_name] / class_means[cls_name].norm()

            d_inter_pairs = []
            cls_names_list = list(class_means.keys())
            for i in range(len(cls_names_list)):
                for j in range(i + 1, len(cls_names_list)):
                    sim = (class_means[cls_names_list[i]] @ class_means[cls_names_list[j]]).item()
                    d_inter_pairs.append(1 - sim)
            S_inter = float(np.mean(d_inter_pairs)) if d_inter_pairs else 0.0

            # separability ratio
            sep_ratio = S_inter / max(D_intra, 1e-8)
        except Exception as e:
            print(f"  [WARN] CLIP encoding failed: {e}")
            D_intra = None
            S_inter = None
            sep_ratio = None
            class_features = {}
    else:
        D_intra = None
        S_inter = None
        sep_ratio = None
        class_features = {}

    # ── V_score ──
    V_score = compute_visual_score(all_descs_flat)

    # ── CLIP token 统计 ──
    clip_token_counts = []
    for desc in all_descs_flat[:500]:  # 采样以避免过慢
        n_tok = estimate_clip_tokens(desc, None)
        clip_token_counts.append(n_tok)
    avg_clip_tokens = float(np.mean(clip_token_counts)) if clip_token_counts else 0

    return {
        "n_classes": n_classes,
        "n_descs_total": len(all_descs_flat),
        "desc_per_class_min": int(np.min(desc_counts)),
        "desc_per_class_max": int(np.max(desc_counts)),
        "desc_per_class_avg": float(np.mean(desc_counts)),
        "avg_chars": avg_chars,
        "avg_words": avg_words,
        "avg_clip_tokens": avg_clip_tokens,
        "dup_rate": dup_rate,
        "dup_details": dup_details[:10],
        "artifact_count": artifact_count,
        "artifact_examples": artifact_examples[:5],
        "V_score": V_score,
        "D_intra": D_intra,
        "S_inter": S_inter,
        "sep_ratio": sep_ratio,
        "n_over_77_tokens": sum(1 for t in clip_token_counts if t > 77),
    }


def print_report(dataset_name, metrics):
    """格式化打印单个数据集的报告。"""
    print(f"\n{'='*70}")
    print(f"  {dataset_name}")
    print(f"{'='*70}")
    print(f"  类别数:        {metrics['n_classes']}")
    print(f"  总描述数:      {metrics['n_descs_total']}")
    print(f"  描述/类:       [{metrics['desc_per_class_min']}, {metrics['desc_per_class_max']}] "
          f"avg={metrics['desc_per_class_avg']:.1f}")
    print(f"  平均长度:      {metrics['avg_chars']:.0f} 字符 / {metrics['avg_words']:.1f} 词 / "
          f"{metrics['avg_clip_tokens']:.1f} CLIP tokens")
    print(f"  超77 token数:   {metrics['n_over_77_tokens']}")
    print(f"  精确重复率:    {metrics['dup_rate']*100:.2f}%")
    print(f"  伪影检出:      {metrics['artifact_count']} 条")
    print(f"  视觉锚定度:    V_score = {metrics['V_score']:.4f}")

    if metrics['D_intra'] is not None:
        print(f"  类内多样性:    D_intra = {metrics['D_intra']:.4f}")
        print(f"  类间可分性:    S_inter = {metrics['S_inter']:.4f}")
        print(f"  可分性比:      sep_ratio = {metrics['sep_ratio']:.2f}")

    if metrics['dup_details']:
        print(f"\n  ── 重复最严重的类 ──")
        for cls_name, rate, count in metrics['dup_details'][:5]:
            print(f"    {cls_name}: {rate*100:.1f}% ({count} 对重复)")

    if metrics['artifact_examples']:
        print(f"\n  ── 伪影示例 ──")
        for pattern, snippet in metrics['artifact_examples'][:3]:
            print(f"    [{pattern}] {snippet}...")


def print_comparison(old_metrics, new_metrics):
    """打印新旧模板对比报告。"""
    print(f"\n{'='*70}")
    print(f"  新旧模板对比")
    print(f"{'='*70}")
    print(f"  {'指标':<25} {'旧':>12} {'新':>12} {'变化':>12}")
    print(f"  {'-'*60}")

    comparisons = [
        ("V_score", "视觉锚定度", "{:.4f}"),
        ("dup_rate", "重复率", "{:.4f}"),
        ("avg_chars", "平均字符", "{:.0f}"),
        ("avg_words", "平均词数", "{:.1f}"),
    ]

    if old_metrics.get("D_intra") is not None:
        comparisons.extend([
            ("D_intra", "类内多样性", "{:.4f}"),
            ("S_inter", "类间可分性", "{:.4f}"),
            ("sep_ratio", "可分性比", "{:.2f}"),
        ])

    for key, label, fmt in comparisons:
        old_v = old_metrics.get(key)
        new_v = new_metrics.get(key)
        if old_v is None or new_v is None:
            continue
        fmt_str = f"  {{:<25}} {fmt:>12} {fmt:>12}"
        print(fmt_str.format(label, old_v, new_v), end="")
        # 变化方向
        if key in ("dup_rate",):
            change = (old_v - new_v) / max(old_v, 1e-8) * 100
            direction = "↓ 更好" if change > 0 else "↑ 变差" if change < 0 else "—"
        else:
            change = (new_v - old_v) / max(old_v, 1e-8) * 100
            direction = "↑ 更好" if change > 0 else "↓ 变差" if change < 0 else "—"
        print(f"  {change:+.1f}% {direction}")


def main():
    args = parse_args()
    templates_dir = args.templates_dir or str(PROJ_ROOT / "templates")

    # ── 对比模式 ──
    if args.compare:
        old_path, new_path = args.compare
        print(f"对比模式: {old_path} vs {new_path}")
        old_data = load_template(old_path)
        new_data = load_template(new_path)

        print("加载 CLIP 模型用于编码...")
        # 构造一个最小 cfg
        from yacs.config import CfgNode
        cfg = CfgNode()
        cfg.MODEL = CfgNode()
        cfg.MODEL.BACKBONE = CfgNode()
        cfg.MODEL.BACKBONE.NAME = "ViT-B/16"
        cfg.DATASET = CfgNode()
        cfg.DATASET.NAME = "FGVCAircraft"  # 不影响模型加载
        cfg.TRAINER = CfgNode()
        cfg.TRAINER.MP_RE = CfgNode()
        cfg.TRAINER.MP_RE.N_PROTO = 50
        cfg.TRAINER.MP_RE.SINGLE_Q = False
        clip_model = load_clip_to_cpu(cfg).cuda()

        old_m = compute_metrics(old_data, clip_model)
        new_m = compute_metrics(new_data, clip_model)
        print_comparison(old_m, new_m)
        return

    # ── 单数据集模式 ──
    if args.dataset:
        datasets = {args.dataset: TEMPLATE_FILES.get(args.dataset)}
        if datasets[args.dataset] is None:
            print(f"未知数据集: {args.dataset}")
            print(f"已知数据集: {list(TEMPLATE_FILES.keys())}")
            sys.exit(1)
    else:
        datasets = TEMPLATE_FILES

    # 加载 CLIP（一次性）
    print("Loading CLIP ViT-B/16 for text encoding...")
    from yacs.config import CfgNode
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
    clip_model = load_clip_to_cpu(cfg).cuda()
    print("CLIP model loaded.\n")

    # ── 全量分析模式 ──
    summary_rows = []
    for ds_name, filename in datasets.items():
        filepath = os.path.join(templates_dir, filename)
        if not os.path.exists(filepath):
            print(f"[SKIP] {ds_name}: 模板文件不存在 ({filepath})")
            continue

        print(f"分析 {ds_name} ({filename})...")
        data = load_template(filepath)
        metrics = compute_metrics(data, clip_model)
        print_report(ds_name, metrics)
        summary_rows.append((ds_name, metrics))

    # ── 汇总表 ──
    if len(summary_rows) > 1:
        print(f"\n{'='*70}")
        print(f"  全数据集汇总")
        print(f"{'='*70}")
        header = f"  {'数据集':<22} {'类数':>4} {'D_intra':>8} {'S_inter':>8} {'sep':>6} {'V_score':>8} {'重复%':>7} {'字符':>6}"
        print(header)
        print(f"  {'-'*68}")
        for ds_name, m in summary_rows:
            d_intra = f"{m['D_intra']:.4f}" if m['D_intra'] is not None else "N/A"
            s_inter = f"{m['S_inter']:.4f}" if m['S_inter'] is not None else "N/A"
            sep = f"{m['sep_ratio']:.2f}" if m['sep_ratio'] is not None else "N/A"
            print(f"  {ds_name:<22} {m['n_classes']:>4} {d_intra:>8} {s_inter:>8} {sep:>6} "
                  f"{m['V_score']:>8.4f} {m['dup_rate']*100:>6.2f}% {m['avg_chars']:>6.0f}")

        # 计算总体均值
        all_d_intra = [m['D_intra'] for _, m in summary_rows if m['D_intra'] is not None]
        all_s_inter = [m['S_inter'] for _, m in summary_rows if m['S_inter'] is not None]
        all_v = [m['V_score'] for _, m in summary_rows]
        all_dup = [m['dup_rate'] for _, m in summary_rows]
        print(f"  {'-'*68}")
        print(f"  {'平均':<22} {'':>4} "
              f"{np.mean(all_d_intra):>8.4f} {np.mean(all_s_inter):>8.4f} "
              f"{np.mean(all_d_intra)/max(np.mean(all_s_inter),1e-8):>6.2f} "
              f"{np.mean(all_v):>8.4f} {np.mean(all_dup)*100:>6.2f}%")

    # 清理
    del clip_model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
