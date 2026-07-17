# Communication Glossary

本文件定义我（Claude Code）与你（lxr）之间的共享沟通术语。目的是消除歧义：当对话中出现以下词汇时，含义是唯一确定的。

---

## 1. 实验规模

### 快速验证

在 **EuroSAT** 上执行 **1 seed、1 epoch** 的完整训练+评测管线。流程：运行 pipeline 脚本 → 产出 `base / novel / hm` 三项指标。目的：**确认管线通畅、代码无语法/导入/配置错误**。不用于衡量模型性能。

> 使用场景：「我先做个快速验证，确认改动不会炸管线。」

### 全量实验 = pipeline 跑完

4 methods × 10 datasets × 3 seeds = **120 个独立任务**，每个任务包含训练+评测。

**"全量实验成功"的唯一定义：120/120 全部产出 base、novel、hm 三项非 None 值。** 任一任务满足以下任一条件即视为失败：
- `status = "fail"`
- `base_acc = None` 或 `novel_acc = None` 或 `hm = None`

> 使用场景：「这个改动需要跑全量实验验证。」= 需要 120/120 成功。

### 部分实验

未覆盖全部 120 个任务的有选择实验。必须明确说明范围，例如：
- "EuroSAT only, 3 seeds" = 1 dataset × 1 method × 3 seeds = 3 tasks
- "4 methods × 3 datasets × 3 seeds" = 36 tasks

> 使用场景：「先在 3 个代表性数据集上跑部分实验看趋势。」

---

## 2. 证据强度

### 可信证据

通过对任务空间的**可量化分析**获得的、**有数字支撑**的、可被确信的事实。不依赖主观感觉、类比推理或"经验直觉"。

可信证据的来源（满足任一即可）：
1. **描述语料分析** — 对 templates / templates_deepseek 中文本的统计量（词频、语义聚类、跨类相似度等）
2. **模型内部探查** — 对权重分布、attention pattern、gate 值、prototype 范数等的定量测量
3. **日志分析** — 对 run.log 中 loss 曲线、acc 收敛速度等的数值提取
4. **小型对照实验** — 控制变量的 A/B 实验，有明确数值结果

> 关键判据：**"这个数字是从哪里来的？"必须能追溯到具体的测量/实验。**

### 参考结论

从**可信证据**或**实际实验结果**出发，经过一步逻辑推导得到的结论。参考结论不是直接测量值，但与测量值存在**明确、可追溯的因果链**。

> 例：从"3 seed avg HM 提升了 1.2"（可信证据）推导出"该改动对泛化有正向影响"（参考结论）。

> 反例：从"改了 attention 结构"直接跳到"应该能提升 HM"——没有数据桥接，既不是可信证据也不是参考结论，属于**推测**。

### 推测

没有可信证据或参考结论支撑的判断。在讨论中可以被提出（作为假设），但必须明确标注为推测，**不得**作为决策依据。

> 使用场景：「我推测增大 N_ASPECTS 可能提升细粒度数据集的性能，但需要实验验证。」

---

## 3. 代码质量

### 干净实现

满足以下全部条件的代码：
- **遵循架构模式** — trainer 使用 constructor injection，继承 `BaseMP_RETrainer`
- **无重复** — 相同的逻辑不出现在两个地方；公共逻辑抽取到 base class 或 utils
- **配置外露** — 所有可调参数通过 yacs config 暴露，不硬编码路径/数值/维度
- **通过 lint** — `yapf` + `flake8` + `isort` 无报错

> 使用场景：「这个实现是干净的，可以直接合入 main。」

### 需要重构

代码**未达到"干净实现"标准**，存在以下一种或多种问题：
- 重复代码块（同一段逻辑 copy-paste 到多个 trainer）
- 硬编码（路径、超参、维度写在代码里而非 config）
- 紧耦合（跨模块直接访问内部状态，绕过 public API）
- 违反注入模式（不通过 `mpre_module` 参数，而是另开通道）

重构时机：**合并子分支到 main 时触发审查**。重构方向：向现有架构模式收敛，而非另起炉灶。

> 使用场景：「功能 OK 但需要重构——把 CoCoOp 和 CoOp 的共享逻辑提到 base class。」

### 临时方案

为实现快速验证而写的、明确知道后续会重构的代码。必须标记 `# TODO: refactor` 并在 commit message 中说明。

> 使用场景：「先用临时方案跑通快速验证，确认效果后再重构。」

---

## 4. 决策阈值

### 基线 (Baseline)

定义于 `docs/5_baselines_re.md`（2026-06-13 复现）。ViT-B/16, 16-shot, base2new protocol, 3 seeds。

| Method     | 10-dataset Avg HM |
|------------|-------------------|
| CoOp       | 74.13             |
| CoCoOp     | 77.62             |
| MaPLe      | 78.76             |
| DePT       | 76.65             |
| PromptSRC  | **81.00**         |

这是衡量 MP-RE 改进幅度的**参照系**。

### SOTA

截至 2026 年，该领域（ViT-B/16, 16-shot, base2new generalization）的最高水平约为 **82% avg HM**。

本项目的目标：**80% avg HM**。

### 有改进 / 有进步

当前 `saves/` 中最新归档的 per-method avg HM 相比基线（或上一版本）的**提升**。

> 当前最新：`saves/deepseek_templates_final_2026-07-17_0534/`
> - DePT_MP_RE: **77.97**（⚠️ sun397 全部失败，实际为 9/10 数据集平均）
> - MaPLe_MP_RE: 76.29
> - CoCoOp_MP_RE: 75.92
> - CoOp_MP_RE: 74.55

### 当前 HM / 当前 ACC

指向 `saves/` 中最新一次 `save-experiment` 归档的 `summary.json` → `per_method_avg_hm`。

获取方式：`python scripts/save_experiment.py --dry-run` 查看当前 results 摘要，或直接读取 `output/results_mp_re.json` 的 `avg_hm` 字段。

### base / novel / HM

**铁律：一律使用 3-seed average 作为最终总结。**

- ❌ 禁止取 best seed（max HM across seeds）
- ❌ 禁止取 best base + best novel 跨 seed 拼凑
- ✅ 每个 dataset 内，先对 3 seeds 的 HM 取平均 → 得到 per-dataset avg HM
- ✅ 跨 10 datasets 取平均 → 得到 per-method avg HM
- ✅ 汇报格式：`{method} on {dataset}: base={b}±{std}, novel={n}±{std}, HM={h}±{std} (3 seeds)`

### HM 计算公式

```
HM = 2 × base_acc × novel_acc / (base_acc + novel_acc)
```

HM 仅在 base_acc 和 novel_acc 均非 None 时有定义。若任一为 None，HM = None，该 seed 不参与平均。

---

## 5. 补充定义

### 固定实验矩阵

| 维度 | 值 |
|------|-----|
| 方法 (4) | CoOp_MP_RE, CoCoOp_MP_RE, DePT_MP_RE, MaPLe_MP_RE |
| 数据集 (10) | caltech101, oxford_pets, stanford_cars, oxford_flowers, food101, fgvc_aircraft, sun397, dtd, eurosat, ucf101 |
| 种子 (3) | 1, 2, 3 |
| 总任务数 | 4 × 10 × 3 = **120** |

### avg HM 计算链

```
per-seed HM
  → per-dataset: mean(seed1_HM, seed2_HM, seed3_HM)
    → per-method: mean(dataset1_avg_HM, ..., dataset10_avg_HM)
      → overall: mean(method1_avg_HM, ..., method4_avg_HM)
```

### 基线方法对照

| 方法 | 无 MP-RE（baseline） | 加 MP-RE（ours） |
|------|---------------------|-------------------|
| CoOp | `trainers/coop.py` | `trainers/coop_mp_re.py` |
| CoCoOp | `trainers/cocoop.py` | `trainers/cocoop_mp_re.py` |
| DePT | `trainers/dept.py` | `trainers/dept_mp_re.py` |
| MaPLe | `trainers/maple.py` | `trainers/maple_mp_re.py` |

### 描述模板

| 目录 | 来源 | 效果 |
|------|------|------|
| `templates/` | GPT 生成（旧） | baseline |
| `templates_deepseek/` | DeepSeek V4 Pro 生成（推荐） | +1.22 avg HM |

---

## 6. 沟通约定

1. **数字 > 感觉** — 任何判断必须有可信证据支撑。如果暂时没有，标注为推测并尽快获取数据。
2. **范围明确** — 每次讨论实验结果时，必须明确是"快速验证""部分实验"还是"全量实验"。
3. **3-seed avg 铁律** — 汇报任何 HM/base/novel 数值时，默认使用 3-seed average。若使用其他统计量必须显式声明。
4. **重构在合入时** — 子分支开发阶段允许临时方案，合入 main 前必须达到"干净实现"标准。
5. **术语一致性** — 本文件定义的术语在对话中应严格使用。新增术语需先补充到本文件。
