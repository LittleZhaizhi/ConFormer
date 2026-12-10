# 东京阶段零代码与结果归档

本目录保存正式评估入口和阶段零结果摘要。当前参照为 `tky-paper-rebuild-full-03`，528,278 参数、最佳第 284 轮；源码清理不改变其模型计算与已发表在本地记录中的指标。

## 文件职责

- `../../model/train.py`：正式训练；默认配置 `../../model/ConFormer.yaml`。
- `evaluate.py`：加载最佳权重，保留预测并计算三个时距及四范围三指标。
- `stage0_results.json`：完整模型及九项消融的高精度实测摘要与来源边界。

## 变体与入口

在训练和评估中使用同一个 `--variant`，以下名称与正式结果一一对应：

| 变体 | 改动边界 |
|---|---|
| `full` | 本轮完整模型参照，默认选项 |
| `no-accident` / `no-regulation` | 屏蔽对应输入通道；评价仍用原始标记 |
| `layernorm` | 两处 GLN 缩放／偏置换为带仿射的普通 LN，保留 α 与注意力条件输入 |
| `mlp` | 双轴注意力换成两个保留条件输入的逐位置 MLP，沿用原融合层与已验收容量设置 |
| `no-alpha` | 两子层门控固定为 1 |
| `no-beta` | 两子层条件偏置固定为 0 |
| `no-gamma` | 两子层条件缩放使用恒等变换 |
| `no-time` / `no-space` | 对应分支输出为零，保留另一轴、拼接及融合规则 |

每项使用独立新训练目录。评估时指定与权重相同的变体，并用同主干完整模型的评估目录计算差值：

```bash
python model/train.py --variant no-alpha --device cuda:0 --data-dir data/TKY --output-dir logs/tky-no-alpha-01
python reproduction/tokyo/evaluate.py --variant no-alpha --device cuda:0 --data-dir data/TKY --checkpoint logs/tky-no-alpha-01/best.pt --baseline-dir logs/tky-full-01-test --output-dir logs/tky-no-alpha-01-test
```

## 场景 MAE 汇总

以下为 full-03 与本轮九项实测值，均按六步合并；本地无事件组不自动等同论文 Normal。

| 变体 | 无事件 | 事故 | 管制 |
|---|---:|---:|---:|
| full-03 | 6.36672 | 8.64140 | 9.12301 |
| no-accident | 6.37311 | 8.70966 | 9.08266 |
| no-regulation | 6.37242 | 8.64652 | 8.89714 |
| layernorm | 6.37195 | 8.68194 | 9.32697 |
| mlp | 6.53849 | 9.18670 | 9.59219 |
| no-alpha | 6.36540 | 8.70825 | 9.08905 |
| no-beta | 6.36593 | 8.66950 | 9.11082 |
| no-gamma | 6.37448 | 8.69771 | 9.20472 |
| no-time | 6.41035 | 8.70559 | 9.06134 |
| no-space | 6.47499 | 9.10403 | 9.43750 |

## 原始产物位置与边界

- 完整模型：服务器 `/data/zhuxu/ConFormer-temp/logs/tky-paper-rebuild-full-03/`。
- 完整模型正式评估：同根目录的 `tky-paper-rebuild-full-03-test/`。
- 九项原批次：`tky-paper-ablation-parallel-2024-01/`；事故输入、γ、空间三项取 `tky-paper-ablation-retry-2024-01/`。
- 九项合并评估：`tky-paper-ablation-parallel-2024-01-test/`。完整指纹和每项来源见 `stage0_results.json`。

本次只归档代码与已有结果摘要，没有重新训练或重算正式东京指标，也未独立下载九项全部原始预测与训练报告。原实验目录不删除，阶段一分支不改动。切换本地分支前暂停 IDE 自动上传，确认目标目录后再手动部署，避免用分支切换覆盖服务器实验。
