#!/usr/bin/env python3
"""MP-RE 新描述生成主脚本。

使用 DeepSeek V4 Pro 的三级提示词架构为数据集生成高质量的
多方面类别描述。输出与现有 _full.json 格式兼容。

用法:
    # 完整三级流程（推荐）
    python scripts/generate_descriptions.py --dataset EuroSAT --output output/templates/

    # 单轮直接生成（快速模式）
    python scripts/generate_descriptions.py --dataset EuroSAT --mode direct --output output/templates/

    # 仅分析某类（调试）
    python scripts/generate_descriptions.py --dataset EuroSAT --class "Forest" --dry-run

环境变量:
    DEEPSEEK_API_KEY  — DeepSeek API 密钥
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

# 将项目根添加到 path
PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from scripts.deepseek_api import DeepSeekClient
from scripts.prompts import (
    build_analysis_messages,
    build_aspect_desc_messages,
    build_contrast_messages,
    build_direct_messages,
    get_dataset_context,
    get_similar_classes,
)
from scripts.quality_filter import DescriptionFilter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── 数据集名称→模板文件名 ──
DATASET_TO_TEMPLATE = {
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

# ── 每个数据集的目标描述数 ──
TARGET_DESCS = {
    "FGVCAircraft": 20,
    "StanfordCars": 20,
    "OxfordFlowers": 20,
    "OxfordPets": 20,
    "Food101": 20,
    "SUN397": 20,
    "DescribableTextures": 20,
    "EuroSAT": 20,
    "UCF101": 20,
    "Caltech101": 20,
    "ImageNet": 20,
}


def parse_args():
    p = argparse.ArgumentParser(description="用 DeepSeek V4 Pro 生成类别描述")
    p.add_argument("--dataset", "-d", required=True, type=str,
                   help="数据集名称 (e.g., EuroSAT, FGVCAircraft)")
    p.add_argument("--class", dest="class_name", type=str, default=None,
                   help="仅生成指定类别（调试用）")
    p.add_argument("--mode", type=str, default="three_stage",
                   choices=["three_stage", "direct"],
                   help="生成模式：three_stage（三级流程）或 direct（单轮直接）")
    p.add_argument("--output", "-o", type=str, default="output/templates",
                   help="输出目录")
    p.add_argument("--model", type=str, default="deepseek-chat",
                   help="DeepSeek 模型名")
    p.add_argument("--n-desc", type=int, default=20,
                   help="每个类的目标描述数")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="生成温度")
    p.add_argument("--dry-run", action="store_true",
                   help="仅打印提示词，不实际调用 API")
    p.add_argument("--classnames-file", type=str, default=None,
                   help="类别名列表的 JSON 文件路径")
    p.add_argument("--resume", type=str, default=None,
                   help="从已有的部分输出文件恢复生成")
    return p.parse_args()


def load_classnames_from_template(dataset: str) -> list[str]:
    """从现有模板文件加载类别名列表。"""
    template_dir = PROJ_ROOT / "templates"
    filename = DATASET_TO_TEMPLATE.get(dataset)
    if not filename:
        raise ValueError(f"未知数据集: {dataset}")
    filepath = template_dir / filename
    if not filepath.exists():
        raise FileNotFoundError(f"模板文件不存在: {filepath}")
    with open(filepath) as f:
        data = json.load(f)
    return list(data.keys())


def parse_json_response(response: str) -> Optional[dict]:
    """安全解析 JSON 响应。支持裸 JSON、截断 JSON、markdown 代码块。"""
    if response is None:
        return None

    import re

    # 尝试1: 直接解析
    try:
        return json.loads(response)
    except (json.JSONDecodeError, TypeError) as e:
        logger.debug(f"直接 JSON 解析失败: {e}")

    # 尝试1b: 修复常见问题后重试
    # - 截断: 补全缺失的 }]}
    # - 多对象: 只取第一个
    fixed = _try_fix_json(response)
    if fixed:
        try:
            return json.loads(fixed)
        except (json.JSONDecodeError, TypeError):
            pass

    # 尝试2: 提取 ```json ... ``` 代码块
    m = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except (json.JSONDecodeError, TypeError):
            pass

    # 尝试3: brace-depth 提取第一个完整 JSON 对象
    start = response.find('{')
    if start >= 0:
        depth = 0
        for i in range(start, len(response)):
            if response[i] == '{':
                depth += 1
            elif response[i] == '}':
                depth -= 1
                if depth == 0:
                    candidate = response[start:i+1]
                    try:
                        return json.loads(candidate)
                    except (json.JSONDecodeError, TypeError):
                        break

    # 尝试4: 如果 JSON 在数组里，提取第一个元素
    start_arr = response.find('[{')
    if start_arr >= 0:
        # Find matching ] for the outer array
        depth = 0
        for i in range(start_arr, len(response)):
            if response[i] == '[':
                depth += 1
            elif response[i] == ']':
                depth -= 1
                if depth == 0:
                    candidate = response[start_arr:i+1]
                    try:
                        arr = json.loads(candidate)
                        if isinstance(arr, list) and len(arr) > 0:
                            return arr[0] if isinstance(arr[0], dict) else {"descriptions": arr}
                    except (json.JSONDecodeError, TypeError):
                        break

    logger.warning(f"无法解析 JSON 响应 (len={len(response)}): {response[:200]}...")
    return None


def _try_fix_json(text: str) -> Optional[str]:
    """尝试修复常见的 JSON 格式问题。"""
    import re
    # 截断修复: 计算未闭合的大括号/中括号，补全
    open_braces = text.count('{') - text.count('}')
    open_brackets = text.count('[') - text.count(']')
    if open_braces > 0 or open_brackets > 0:
        # 检查最后一个字符是否像是被截断的
        last_non_ws = text.rstrip()[-1] if text.rstrip() else ''
        if last_non_ws in (',', ':', '"'):
            text = text.rstrip()[:-1]  # 移除可能被截断的片段
        fixed = text.rstrip() + ']' * open_brackets + '}' * open_braces
        return fixed
    return None


def extract_descriptions(result) -> list[str]:
    """从解析结果中提取描述列表，处理各种嵌套格式。

    Args:
        result: parse_json_response 返回的 dict 或解析后的对象

    Returns:
        list of description strings
    """
    if result is None:
        return []
    if not isinstance(result, dict):
        return []

    raw = result.get("descriptions", [])
    if not isinstance(raw, list):
        return []

    descs = []
    for item in raw:
        if isinstance(item, str):
            descs.append(item)
        elif isinstance(item, list):
            # 嵌套列表 → 展平
            for sub in item:
                if isinstance(sub, str):
                    descs.append(sub)
        elif isinstance(item, dict):
            # 对象 → 提取描述字段
            d = item.get("description", item.get("desc", str(item)))
            if isinstance(d, str):
                descs.append(d)
    return descs


def generate_three_stage(
    client: DeepSeekClient,
    dataset: str,
    class_name: str,
    target_count: int = 20,
    temperature: float = 0.7,
    dry_run: bool = False,
) -> list[str]:
    """三级流程生成描述。

    Stage 1: 分析类别视觉方面
    Stage 2: 逐方面生成描述（每方面3-5条）
    Stage 3: 生成对比描述（区分相似类）
    """
    dataset_context = get_dataset_context(dataset)
    similar = get_similar_classes(dataset, class_name)
    n_aspects = 4
    descs_per_aspect = max(3, target_count // n_aspects)
    n_contrast = max(2, target_count // 8)

    all_descs = []

    # ── Stage 1: Class Analysis ──
    logger.info(f"  [{class_name}] Stage 1: 分析视觉方面...")
    msgs = build_analysis_messages(dataset, class_name, similar)

    if dry_run:
        logger.info(f"    [DRY RUN] system: {msgs[0]['content'][:100]}...")
        logger.info(f"    [DRY RUN] user: {msgs[1]['content'][:200]}...")
    else:
        resp = client.chat_json(msgs, temperature=0.3, max_tokens=1024)
        analysis = parse_json_response(resp)
        if analysis and "aspects" in analysis:
            aspects = analysis["aspects"]
            logger.info(f"    识别出 {len(aspects)} 个方面: "
                        f"{[a.get('aspect', '?') for a in aspects]}")
        else:
            logger.warning(f"    方面分析失败，使用默认方面")
            aspects = [
                {"aspect": "shape", "features": ["overall form", "silhouette", "proportions"],
                 "discriminators": "distinctive shape characteristics"},
                {"aspect": "color", "features": ["primary colors", "color patterns", "markings"],
                 "discriminators": "distinctive color patterns"},
                {"aspect": "texture", "features": ["surface texture", "material appearance", "pattern detail"],
                 "discriminators": "distinctive texture qualities"},
                {"aspect": "parts", "features": ["distinctive components", "structural features", "key elements"],
                 "discriminators": "distinctive part arrangement"},
            ]

        # ── Stage 2: Per-Aspect Descriptions ──
        for aspect in aspects[:n_aspects]:
            aspect_name = aspect.get("aspect", "appearance")
            features = aspect.get("features", ["distinctive visual characteristics"])
            discriminators = aspect.get("discriminators", "differs from similar classes")
            logger.info(f"  [{class_name}] Stage 2: 生成 [{aspect_name}] 描述...")

            msgs2 = build_aspect_desc_messages(
                dataset, class_name, aspect_name,
                features, discriminators, similar,
                n_descriptions=descs_per_aspect,
            )
            if dry_run:
                logger.info(f"    [DRY RUN] 生成 {descs_per_aspect} 条 [{aspect_name}] 描述")
                continue

            resp2 = client.chat_json(msgs2, temperature=temperature, max_tokens=2048)
            result = parse_json_response(resp2)
            descs = extract_descriptions(result)
            descs = [d.strip() for d in descs if d and len(d.strip()) > 10]
            all_descs.extend(descs)
            logger.info(f"    获得 {len(descs)} 条 [{aspect_name}] 描述")

        # ── Stage 3: Contrastive Descriptions ──
        for contrast_class in similar[:2]:  # 最多2个相似类
            logger.info(f"  [{class_name}] Stage 3: 对比 [{contrast_class}]...")
            msgs3 = build_contrast_messages(
                dataset, class_name, contrast_class,
                n_descriptions=n_contrast,
            )
            if dry_run:
                logger.info(f"    [DRY RUN] 生成 {n_contrast} 条对比描述 vs {contrast_class}")
                continue

            resp3 = client.chat_json(msgs3, temperature=temperature, max_tokens=2048)
            result = parse_json_response(resp3)
            descs = extract_descriptions(result)
            descs = [d.strip() for d in descs if d and len(d.strip()) > 10]
            all_descs.extend(descs)
            logger.info(f"    获得 {len(descs)} 条对比描述 vs {contrast_class}")

    return all_descs


def generate_direct(
    client: DeepSeekClient,
    dataset: str,
    class_name: str,
    target_count: int = 20,
    temperature: float = 0.7,
    dry_run: bool = False,
) -> list[str]:
    """单轮直接生成多方面描述。"""
    dataset_context = get_dataset_context(dataset)
    similar = get_similar_classes(dataset, class_name)

    logger.info(f"  [{class_name}] 直接生成 {target_count} 条多方面描述...")
    msgs = build_direct_messages(
        dataset, class_name, similar, dataset_context,
        n_descriptions=target_count,
    )

    if dry_run:
        logger.info(f"    [DRY RUN] system: {msgs[0]['content'][:150]}...")
        logger.info(f"    [DRY RUN] user: {msgs[1]['content'][:200]}...")
        return []

    # Use plain chat (no JSON format) for robust line-by-line parsing
    resp = client.chat(msgs, temperature=temperature, max_tokens=8192)
    if not resp:
        return []

    # Parse: one description per line, skip empty/label lines
    descs = []
    for line in resp.strip().split('\n'):
        line = line.strip()
        # Skip lines that are just JSON wrappers, numbering, or empty
        if not line or line in ('{', '}', '[', ']', '},', '],'):
            continue
        # Strip JSON artifact prefixes
        if line.startswith('"descriptions"'):
            continue
        # Remove leading numbering like "1. " or "1) "
        import re
        line = re.sub(r'^\d+[\.\)]\s*', '', line)
        # Remove JSON string wrapping if present
        if line.startswith('"') and line.endswith('",'):
            line = line[1:-2]
        elif line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        # Unescape JSON strings
        line = line.replace('\\"', '"').replace('\\n', ' ').replace('\\\\', '\\')
        line = line.strip()
        if line and len(line) > 10:
            descs.append(line)

    return descs


def main():
    args = parse_args()
    dataset = args.dataset
    dataset_context = get_dataset_context(dataset)

    if not dataset_context:
        logger.warning(f"数据集 '{dataset}' 没有预设上下文，生成质量可能受限")

    # ── 加载类名 ──
    if args.classnames_file:
        with open(args.classnames_file) as f:
            classnames = json.load(f)
    else:
        classnames = load_classnames_from_template(dataset)

    logger.info(f"数据集: {dataset} ({len(classnames)} 类)")
    logger.info(f"模式: {args.mode}, 目标描述数: {args.n_desc}")

    if args.class_name:
        classnames = [c for c in classnames if c.lower() == args.class_name.lower()]
        if not classnames:
            logger.error(f"类 '{args.class_name}' 未找到")
            sys.exit(1)

    # ── 恢复 ──
    done_classes = {}
    output_file = None
    if args.output:
        os.makedirs(args.output, exist_ok=True)
        template_name = DATASET_TO_TEMPLATE.get(dataset, f"{dataset.lower()}_prompts_full.json")
        # 使用新文件名以区别于旧版本
        output_file = os.path.join(args.output, template_name.replace(".json", "_deepseek.json"))

    if args.resume and os.path.exists(args.resume):
        with open(args.resume) as f:
            done_classes = json.load(f)
        logger.info(f"从 {args.resume} 恢复，已完成 {len(done_classes)} 类")

    # ── 初始化 ──
    client = None if args.dry_run else DeepSeekClient(model=args.model)
    desc_filter = DescriptionFilter()

    # ── 逐类生成 ──
    results = dict(done_classes)  # 保留已完成的
    n_total = len(classnames)
    for i, cls in enumerate(classnames):
        if cls in results and len(results[cls]) >= args.n_desc:
            logger.info(f"[{i+1}/{n_total}] {cls} — 跳过（已有 {len(results[cls])} 条）")
            continue

        logger.info(f"[{i+1}/{n_total}] 生成 {cls}...")
        t_start = time.time()

        try:
            if args.mode == "three_stage":
                raw_descs = generate_three_stage(
                    client, dataset, cls, args.n_desc, args.temperature, args.dry_run,
                )
            else:
                raw_descs = generate_direct(
                    client, dataset, cls, args.n_desc, args.temperature, args.dry_run,
                )
        except Exception as e:
            logger.error(f"  [{cls}] 生成失败: {type(e).__name__}: {e}")
            raw_descs = []

        # 过滤
        clean_descs = desc_filter.filter_with_diversity(
            raw_descs, class_name=cls, target_count=args.n_desc,
        )

        elapsed = time.time() - t_start
        results[cls] = clean_descs
        logger.info(f"  [{cls}] → {len(clean_descs)} 条有效描述 "
                    f"({len(raw_descs)} 原始), 耗时 {elapsed:.1f}s")

        # 实时保存（每5个类或最后一个）
        if output_file and (i % 5 == 0 or i == n_total - 1):
            with open(output_file, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"  已保存到 {output_file}")

        # API 请求间隔
        if not args.dry_run and i < n_total - 1:
            time.sleep(1.5)

    # ── 最终输出 ──
    if output_file:
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"\n输出文件: {output_file}")
        logger.info(f"类别数: {len(results)}")
        desc_counts = [len(v) for v in results.values()]
        logger.info(f"描述数: min={min(desc_counts)}, max={max(desc_counts)}, "
                    f"avg={sum(desc_counts)/len(desc_counts):.1f}")

    if client:
        stats = client.get_stats()
        logger.info(f"API 统计: {stats}")

    filter_stats = desc_filter.get_stats()
    logger.info(f"过滤统计: {filter_stats}")


if __name__ == "__main__":
    main()
