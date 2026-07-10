# MP-RE Framework — AI Developer Guide

## 1. Quick Navigation

| 入口 | 用途 |
|------|------|
| `train.py` | 单任务训练/评估 (Dassl兼容) |
| `mpre/models/` | 共享模型组件 (A-D) |
| `mpre/enhancement/module.py` | MPREModule核心 (F) — 构造注入 |
| `mpre/enhancement/losses.py` | 纯损失函数 (E) |
| `trainers/coop_mp_re.py` | CoOp+MP-RE 参考实现 |
| `configs/trainers/` | 方法YAML配置 |
| `templates/` | GPT描述JSON |
| `tests/` | 黑盒测试 |

## 2. How to Run

### 2.1 Single Task
```bash
python train.py --root ../DATA --trainer CoOp_MP_RE \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/CoOp/vit_b16.yaml \
  --output-dir output/test --seed 1 \
  TRAINER.COOP.N_CTX 2 OPTIM.MAX_EPOCH 200
```

### 2.2 Eval Only
```bash
python train.py --eval-only --model-dir output/test --trainer CoOp_MP_RE \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/CoOp/vit_b16.yaml
```

## 3. Architecture

### 3.1 MP-RE Injection Pattern

```python
# In any method's CustomCLIP:
class XxxCustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model, mpre_module=None):
        self.mpre = mpre_module  # None → vanilla, MPREModule → +MP-RE

    def forward(self, image, label=None):
        text_features = self.text_encoder(prompts, ...)
        # 1-line MP-RE injection:
        if self.mpre is not None:
            text_features = self.mpre.enhance_text_features(text_features)
        logits = logit_scale * image_features @ text_features.t()
        ...

# In trainer:
if self.mpre is not None:
    extra_losses = self.mpre.compute_extra_losses(tf, imf, labels)
    total_loss += weight * extra_losses['infonce'] + weight * extra_losses['aspect_div']
```

### 3.2 MPREModule Public API

| Method | Input | Output | Purpose |
|--------|-------|--------|---------|
| `enhance_text_features(tf)` | (N,D) | (N,D) | Core: gate×proto residual |
| `get_text_prototypes(idx)` | optional indices | (N,D) | Cross-attn or mean pooling |
| `get_aspect_prototypes(idx)` | optional indices | (N,K,D) | Per-aspect features |
| `compute_visual_prototype(imf, labels)` | (B,D), (B,) | (C,D) | Per-class mean from batch |
| `compute_extra_losses(tf, imf, labels)` | tensors | dict | InfoNCE + aspect div |

### 3.3 Module Dependencies

```
A (clip_utils)  ← 独立
B (text_encoder) ← 依赖CLIP attrs
C (cross_attn)   ← 独立
D (desc_loader)  ← 依赖 A
E (losses)       ← 独立
F (MPREModule)   ← 依赖 C + D + E
G (methods/*)    ← 依赖 A + B + F
```

## 4. How to Add a New Method

1. Create `mpre/methods/<name>/model.py`:
   - Define `XxxPromptLearner(nn.Module)` — method-specific prompt construction
   - Define `XxxCustomCLIP(nn.Module)` — accepts optional `mpre_module`
   - Import `TextEncoder` from `mpre.models.text_encoder`

2. Create `mpre/methods/<name>/trainer.py`:
   - Subclass `TrainerBase` or existing TrainerX
   - In `forward_backward()`, call `self.mpre.compute_extra_losses(...)` if mpre present

3. Create `configs/trainers/<Name>/` with YAML config

4. Add `import trainers.<name>_mp_re` in `train.py`

5. Run test: `python train.py --trainer <Name>_MP_RE ...`

## 5. How to Add a New Ablation

1. Create `configs/experiments/ablations/<name>.yaml`
2. Define sweep parameters as CLI overrides
3. Run via pipeline or shell loop

## 6. Common Tasks

### Gate ablation
```bash
# Vary gate from 0.1 to 1.0
for gate in 0.1 0.3 0.5 0.7 1.0; do
  python train.py ... TRAINER.MP_RE.GATE_TEMPERATURE $gate
done
```

### Disable InfoNCE (text-only MP-RE)
```bash
python train.py ... TRAINER.MP_RE.USE_VISUAL False
```

### Disable cross-attention (mean prototype)
```bash
python train.py ... TRAINER.MP_RE.USE_ASPECT False
```

### Compare with vanilla baseline
```bash
python train.py --trainer CoOp ...  # vanilla
python train.py --trainer CoOp_MP_RE ...  # +MP-RE
```

## 7. Repository Constraints

- ViT-B/16 backbone only
- Base-to-new generalization protocol (16-shot)
- 11 datasets with GPT descriptions
- Dassl-compatible config system (yacs)
- PyTorch 2.x + CUDA required
