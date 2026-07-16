#!/bin/bash
# 批量生成所有数据集的 DeepSeek 描述
# 用法: bash scripts/generate_all.sh [--mode three_stage|direct] [--dry-run]
#
# 需要: DEEPSEEK_API_KEY 环境变量

set -euo pipefail

MODE="${1:-three_stage}"
if [ "$MODE" = "--mode" ]; then
    MODE="${2:-three_stage}"
    shift 2 || true
fi

DRY_RUN=""
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN="--dry-run"
fi

OUTPUT_DIR="output/templates_deepseek"
mkdir -p "$OUTPUT_DIR"

# 数据集列表（按优先级：先用小数据集验证，再处理大数据集）
DATASETS=(
    "EuroSAT"           # 10类，最快验证
    "FGVCAircraft"      # 100类，细粒度关键数据集
    "OxfordFlowers"     # 102类
    "OxfordPets"        # 37类
    "DescribableTextures"  # 47类
    "Caltech101"        # 102类
    "Food101"           # 101类
    "UCF101"            # 101类
    "SUN397"            # 397类
    "StanfordCars"      # 196类，描述最多（90→20）
    "ImageNet"          # 998类，最大
)

echo "============================================"
echo "  MP-RE DeepSeek 描述批量生成"
echo "  模式: $MODE"
echo "  输出: $OUTPUT_DIR"
echo "  数据集: ${#DATASETS[@]} 个"
echo "============================================"

if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
    echo "[ERROR] DEEPSEEK_API_KEY 未设置"
    echo "请运行: export DEEPSEEK_API_KEY=sk-xxxx"
    exit 1
fi

START_TIME=$(date +%s)

for ds in "${DATASETS[@]}"; do
    echo ""
    echo "────────────────────────────────────────────"
    echo "  数据集: $ds"
    echo "────────────────────────────────────────────"

    python scripts/generate_descriptions.py \
        --dataset "$ds" \
        --mode "$MODE" \
        --output "$OUTPUT_DIR" \
        $DRY_RUN

    echo "  ✓ $ds 完成"
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "============================================"
echo "  全部完成！总耗时: $((ELAPSED/60)) 分钟 $((ELAPSED%60)) 秒"
echo "  输出目录: $OUTPUT_DIR"
echo "============================================"
