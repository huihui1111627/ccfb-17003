# treec — 树集成模型推理编译器

把训练好的 GBM 树模型（自己训练的或 XGBoost / LightGBM 导出的）**编译**成适合批量计算的扁平数组结构，再用 numpy 向量化执行。配套一个监控网页，查看每棵树的形状、编译策略、内存占用、单条样本的节点路径和相对朴素实现的速度。

## 快速开始

```bash
# 1. 验收：固定种子训练 5 种模型 + 30 万条数据逐位核对 + 测速（约 5 分钟）
python3 scripts/run_acceptance.py

# 2. 打开监控网页
python3 webapp/app.py --port 8000    # 然后访问 http://127.0.0.1:8000/

# 3. 单元测试 / 导入器对真实库的验证
python3 tests/test_core.py
python3 tests/test_importers.py
```

## 用法

```python
import numpy as np
from treec import train, TrainParams, compile_ensemble, predict, predict_proba

ens = train(X, y, "binary", cat_features=(9, 10, 11),
            params=TrainParams(n_trees=200, max_depth=8))
cm = compile_ensemble(ens, quantize="float16", verify_X=X_batch)

scores = predict(cm, X_batch)                 # (n, out_dim) margin
proba  = predict_proba(cm, X_batch)           # 二分类/多分类概率
part   = predict(cm, X_batch, n_trees=50)     # 只用前 50 棵树（需求 6）
scores, paths = predict(cm, X[:64], return_paths=True)  # 每条样本走的节点
```

导入外部模型（回归 / 二分类 / 多分类，含缺失方向与类别划分）：

```python
from treec import import_xgboost, import_lightgbm
ens = import_xgboost(booster_or_path)    # XGBoost Booster 或模型文件
ens = import_lightgbm(booster_or_path)   # LightGBM Booster 或文本模型
```

## 编译的两套执行策略（需求 4、5）

编译器按每棵树的形状自动选择，网页上能看到每棵树选了哪种：

| 树的形状 | 策略 | 结构 |
|---|---|---|
| 浅而满（深度 ≤10 且填充率 ≥40%） | `dense_heap` | 嵌入满树堆布局，子节点即 `2i+1/2i+2`，**不存子指针**，定长步数 |
| 深而稀 | `sparse` | 显式 left/right 数组，全部到叶子即提前退出，**绝不补齐**，深度 40 的链树也只占实际节点的内存 |

## 关键语义

- **缺失值**（需求 2）：每个节点记录训练时学出的默认方向，NaN 按默认方向走；LightGBM 的 `missing_type=Zero`（NaN 当 0 比较）也原样保留。
- **类别特征**（需求 3）：节点存一个 uint64 位掩码，一个节点可以把任意多个类别（≤64 个类目）分到同一边。
- **阈值低精度**（需求 7）：阈值可压成 float16/float32。量化逐棵树验证——只要验证集里没有特征值落在原阈值与量化阈值之间，路径就不可能改变；验证不过的树自动回退更宽精度。验收时用整个 30 万条批次做验证集，并断言量化前后逐位一致。
- **多分类**（需求 8）：自训练模型用**多输出叶子**（一个叶子直接存 K 个类别的分数），一次遍历出全部类别，类别多时遍历成本与二分类相同；XGBoost/LightGBM 的一类一树布局也支持（`target_cols` 记录每棵树写哪个类别）。
- **比较方向**：XGBoost 是 `x < t`，LightGBM 是 `x <= t`，编译结构里用 `leq` 标志区分，保证导入模型逐位复现。

## 逐位一致的依据

朴素实现（`treec/naive.py`）逐树、逐条、逐节点遍历，float64 按树序累加。编译后的批量执行对每条样本仍按**相同的树序**累加**相同的叶子值**（float64），量化阈值经路径等价验证，因此每条样本的预测值与朴素实现**逐位相同**。验收脚本在 30 万条上核对（纯 Python 朴素实现核对 2000 条子集 + numpy 逐树参照实现核对全量）。

## 目录

```
treec/            推理编译器包
  model.py        树/集成数据结构（未编译，float64）
  trainer.py      简易 GBM 训练器（回归/二分类/多分类，缺失+类别特征）
  compiler.py     编译：策略选择、堆布局、阈值量化验证
  engine.py       编译后批量推理（分块向量化）
  naive.py        朴素参照实现（正确性 oracle + 速度基线）
  importers.py    XGBoost / LightGBM 导入
  benchmark.py    计时与内存统计
webapp/           监控网页（纯 stdlib 服务器 + 单页 dashboard）
scripts/run_acceptance.py   验收脚本
results/          验收产出（summary.json、每棵树表、路径、日志）
tests/            单元测试与导入器验证
```
