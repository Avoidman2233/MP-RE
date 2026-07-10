# MP-RE: Meta-Prototype Residual Enhancement for Prompt Learning

独立开发仓库，用于 MP-RE（论文更名 MQDE）方法的快速实验与研究。

## 核心方法

MP-RE 通过单行残差操作增强任意 CLIP prompt learning 方法：

```
text_features = normalize(text_features + sigmoid(gate) × prototype)
```

通过 GPT 生成的类别描述构造原型，可学习 sigmoid 门控实现逐类自适应。

## 快速开始

```bash
# 环境准备
conda activate atprompt
cd /home/lxr/Desktop/LVLM/MP-RE

# 单任务训练 (CoOp + MP-RE, OxfordPets, 1 epoch)
python train.py \
  --root /home/lxr/Desktop/LVLM/DATA \
  --trainer CoOp_MP_RE \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/CoOp/vit_b16.yaml \
  --output-dir output/test_run \
  --seed 1 \
  TRAINER.COOP.N_CTX 2 \
  OPTIM.MAX_EPOCH 1 \
  TRAINER.MP_RE.USE_PROTOTYPE True \
  TRAINER.MP_RE.USE_VISUAL True \
  TRAINER.MP_RE.USE_ASPECT True
```

## 目录结构

```
MP-RE/
├── mpre/                          # 核心库
│   ├── models/                    # 共享模型组件
│   │   ├── clip_utils.py          # CLIP模型加载 (Module A)
│   │   ├── text_encoder.py        # 文本编码器 (Module B)
│   │   ├── cross_attention.py     # 多头交叉注意力 (Module C)
│   │   └── description_loader.py  # GPT描述加载 (Module D)
│   ├── enhancement/               # MP-RE增强模块
│   │   ├── module.py              # MPREModule核心 (Module F)
│   │   └── losses.py              # InfoNCE + Diversity loss (Module E)
│   ├── methods/                   # 方法实现 (Module G)
│   │   ├── coop/                  # CoOp + MP-RE
│   │   ├── cocoop/                # CoCoOp + MP-RE
│   │   ├── dept/                  # DePT + MP-RE
│   │   ├── maple/                 # MaPLe + MP-RE
│   │   └── promptsrc/             # PromptSRC + MP-RE
│   └── engine/
│       └── logger.py              # 结构化日志
├── trainers/                      # Dassl兼容trainer（过渡期）
├── configs/                       # 配置文件
├── templates/                     # GPT描述JSON
├── tests/                         # 黑盒测试
├── clip/                          # CLIP模型代码
└── Dassl.pytorch/                 # Dassl框架
```

## 模块测试

```bash
# 运行单个模块黑盒测试
python tests/test_losses.py
python tests/test_cross_attention.py
python tests/test_text_encoder.py
python tests/test_description_loader.py  # 需要GPU
python tests/test_mpre_module.py         # 需要GPU
```

## 支持的训练器

| Trainer Name | 方法 | MP-RE |
|-------------|------|-------|
| `CoOp` | Context Optimization | — |
| `CoOp_MP_RE` | CoOp + MP-RE | ✅ |
| `CoCoOp` | Conditional CoOp | — |
| `CoCoOp_MP_RE` | CoCoOp + MP-RE | ✅ |
| `DePT` | DePT | — |
| `DePT_MP_RE` | DePT + MP-RE | ✅ |
| `MaPLe` | Multi-modal Prompt Learning | — |
| `MaPLe_MP_RE` | MaPLe + MP-RE | ✅ |
| `PromptSRC` | PromptSRC | — |
| `PromptSRC_MP_RE` | PromptSRC + MP-RE | ✅ |

## MP-RE 配置参数

```python
TRAINER.MP_RE.USE_PROTOTYPE = True      # 启用原型增强
TRAINER.MP_RE.USE_VISUAL = True          # InfoNCE视觉对齐
TRAINER.MP_RE.USE_ASPECT = True          # 多方面分解
TRAINER.MP_RE.N_PROTO = 20               # 每类最大描述数
TRAINER.MP_RE.N_ASPECTS = 4              # Aspect查询数
TRAINER.MP_RE.INFONCE_WEIGHT = 0.1       # InfoNCE损失权重
TRAINER.MP_RE.ASPECT_DIV_WEIGHT = 0.05   # 多样性损失权重
TRAINER.MP_RE.DIV_TYPE = "abs_cos"       # 多样性公式
TRAINER.MP_RE.SINGLE_Q = False           # 单查询消融
```
