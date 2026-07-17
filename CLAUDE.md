# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MP-RE (Meta-Prototype Residual Enhancement) enhances CLIP-based prompt learning methods with a single-line residual operation:

```
text_features = normalize(text_features + sigmoid(gate) × prototype)
```

GPT/DeepSeek-generated class descriptions are used to construct prototypes via multi-aspect cross-attention, with a learnable sigmoid gate for adaptive enhancement. The project follows the **base-to-new generalization protocol** (16-shot training on base classes, evaluation on novel classes) across 10 datasets.

## Key Commands

### Single task training
```bash
python train.py --root /home/lxr/Desktop/LVLM/DATA --trainer CoOp_MP_RE \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/CoOp/vit_b16.yaml \
  --output-dir output/test_run --seed 1 \
  TRAINER.COOP.N_CTX 2 OPTIM.MAX_EPOCH 200
```

### Switch between description templates
```bash
# Old GPT templates (default)
TRAINER.MP_RE.TEMPLATE_DIR templates

# DeepSeek V4 Pro templates (recommended, +1.22 avg HM)
TRAINER.MP_RE.TEMPLATE_DIR templates_deepseek
```

### Full experiment pipelines
```bash
python run_mp_re_pipeline.py        # MP-RE: 4 methods × 10 datasets × 3 seeds (Ray-based)
python run_baseline_pipeline.py     # Baseline: 4 methods × 10 datasets × 3 seeds
```

### Run tests
```bash
python tests/test_losses.py              # No GPU needed
python tests/test_cross_attention.py     # No GPU needed
python tests/test_text_encoder.py        # Needs GPU
python tests/test_clip_utils.py          # Needs GPU
python tests/test_description_loader.py  # Needs GPU
python tests/test_mpre_module.py         # Needs GPU
python tests/test_integration.py         # Needs GPU — 4 methods × 1 epoch on EuroSAT
```

### Description generation (DeepSeek API)
```bash
export DEEPSEEK_API_KEY=sk-xxxx
python scripts/generate_descriptions.py --dataset EuroSAT --output output/templates_deepseek
python scripts/analyze_templates.py              # Analyze template quality
python scripts/evaluate_descriptions.py --old ... --new ...  # Compare old vs new
```

### Linting
```bash
yapf --style='{based_on_style: google, column_limit: 100}' -i <file>
flake8 <file>
isort <file>
```

## Architecture

### Module dependency graph

```
mpre/models/clip_utils.py (A)         ← standalone — loads CLIP ViT-B/16
mpre/models/text_encoder.py (B)       ← depends on CLIP attributes from (A)
mpre/models/cross_attention.py (C)    ← standalone — multi-head cross-attention
mpre/models/description_loader.py (D) ← depends on (A) — loads description JSONs
mpre/enhancement/losses.py (E)        ← standalone — InfoNCE + aspect diversity losses
mpre/enhancement/module.py (F)        ← depends on (C) + (D) + (E) — MPREModule core
trainers/*.py (G)                     ← depends on (A) + (B) + (F) — method implementations
```

### MP-RE injection pattern

Every MP-RE trainer follows constructor-injection. The `CustomCLIP` class accepts an optional `mpre_module`:

```python
class XxxCustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model, mpre_module=None):
        self.mpre = mpre_module  # None = vanilla, MPREModule = +MP-RE

    def forward(self, image, label=None):
        text_features = self.text_encoder(prompts, ...)
        if self.mpre is not None:
            text_features = self.mpre.enhance_text_features(text_features)
        logits = logit_scale * image_features @ text_features.t()
        ...
```

Trainer `forward_backward()`:
```python
if self.mpre is not None:
    extra_losses = self.mpre.compute_extra_losses(img_feat, labels)
    total_loss += weight * extra_losses['infonce']
```

Consult `trainers/coop_mp_re.py` as the reference implementation. `trainers/maple_mp_re.py` is the best-behaved consumer of the shared `BaseMP_RETrainer`.

### MPREModule public API (`mpre/enhancement/module.py`)

| Method | Purpose |
|--------|---------|
| `enhance_text_features(tf)` | Core: gate × prototype residual → re-normalize |
| `get_text_prototypes(idx)` | Cross-attention or mean-pooled prototypes from descriptions |
| `get_aspect_prototypes(idx)` | Per-aspect prototype features (for diversity loss) |
| `compute_visual_prototype(imf, labels)` | Per-class mean visual prototype from batch |
| `compute_extra_losses(imf, labels)` | Returns dict with `infonce` and `aspect_div` losses |

### Trainer organization

All trainers live in `trainers/`. Each supported method has two files:
- `<name>.py` — vanilla baseline trainer
- `<name>_mp_re.py` — baseline + MP-RE injection

Supported MP-RE methods: `CoOp`, `CoCoOp`, `DePT`, `MaPLe`. All inherit from `BaseMP_RETrainer` (`trainers/base_mp_re.py`).

### Key directories

| Directory | Purpose | Modify? |
|-----------|---------|---------|
| `mpre/` | Core library (models, enhancement, engine) | Yes |
| `trainers/` | Dassl-compatible trainer implementations | Yes |
| `scripts/` | Description generation & analysis tools | Yes |
| `templates/` | Original GPT descriptions | Read-only |
| `templates_deepseek/` | DeepSeek V4 Pro descriptions (+1.22 HM) | Read-only |
| `configs/` | YAML configs (datasets + trainer variants) | Yes |
| `Dassl.pytorch/` | Vendored Dassl v0.6.3 framework | **Never** |
| `clip/` | Custom CLIP model variants | Rarely |

## Configuration system

Uses yacs. Defaults are defined in `train.py`'s `extend_cfg()`. YAML files only contain overrides. CLI overrides: `NAMESPACE.KEY VALUE` (no `--` prefix).

Key MP-RE config:
```python
TRAINER.MP_RE.USE_PROTOTYPE = True     # Enable prototype enhancement
TRAINER.MP_RE.USE_VISUAL = True        # InfoNCE visual alignment loss
TRAINER.MP_RE.N_PROTO = 20             # Max descriptions per class
TRAINER.MP_RE.N_ASPECTS = 4            # Number of aspect queries
TRAINER.MP_RE.INFONCE_WEIGHT = 0.1     # InfoNCE loss weight
TRAINER.MP_RE.INFONCE_TEMP = 0.2       # InfoNCE temperature
TRAINER.MP_RE.ASPECT_DIV_WEIGHT = 0.0  # Aspect diversity loss (0 = disabled)
TRAINER.MP_RE.ASPECT_DIV_TYPE = "abs_cos"  # Diversity loss formulation
TRAINER.MP_RE.MPRE_LR_RATIO = 0.5      # LR ratio for MPRE vs prompt params
TRAINER.MP_RE.GATE_LR_RATIO = 1.0      # Proto_gate LR ratio
TRAINER.MP_RE.GATE_TEMPERATURE = 0.5   # Sigmoid gate temperature
TRAINER.MP_RE.TEMPLATE_DIR = "templates"  # Set to "templates_deepseek" for new descs
TRAINER.MP_RE.SINGLE_Q = False         # Single-query ablation
```

## Skills

### save-experiment
当用户或 AI 提及"实验结果"、"实验记录"、"保存实验"、"存档"、"pipeline 结果"时触发。
自动运行 `python scripts/save_experiment.py` 将当前 `output/results_mp_re.json` 归档到 `./saves/<name>_<timestamp>/`。

归档结构:
```
saves/<name>_<timestamp>/
  summary.json                          # 实验元信息 + 方法级 HM 汇总
  results/<method>/<dataset>.json       # 3 seeds: base/novel/hm
  logs/<method>/<dataset>/seed<N>.log   # 训练日志
```

参数: `--name` 自定义实验名，`--dry-run` 预览。

## Research Mode (此分支专用)

当前分支 `寻找问题` 处于调研阶段，**不得写代码、不得跑训练**。

### 强制规则
1. 讨论任何方法、文献、领域进展时，**必须先调用 WebSearch** 查找 2024-2026 年最新工作
2. 不得仅凭训练数据中的知识给出判断或建议
3. 输出研究建议时必须附上搜索来源
4. 优先搜索关键词：prompt tuning limitations, vision-language few-shot generalization,
   mechanistic interpretability VL models, information bottleneck prompt learning,
   adapter-based fine-tuning failure modes, 2025 2026 VL prompt learning survey

## Constraints

- ViT-B/16 backbone only (no RN50, no ViT-L)
- Base-to-new generalization protocol, 16-shot
- PyTorch 2.x + CUDA, conda environment: `atprompt`
- Data root: `/home/lxr/Desktop/LVLM/DATA`
- Dassl.pytorch/ is vendored and immutable
- Dassl.pytorch/ is vendored and immutable
