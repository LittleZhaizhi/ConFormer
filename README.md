# ConFormer 稳定主干

`main` 保存当前已确认的完整模型及训练、正式评估代码。当前主干来自已验收的 full-03：六类嵌入各 16 维，1 个同时包含空间、时间注意力与前馈的完整块，共 528,278 个可训练参数。图条件保留六个历史时刻，并进入 K/V 与条件调节。

原论文与公开代码来自 [Dreamzz5/ConFormer](https://github.com/Dreamzz5/ConFormer)。本地宽度、层数、图处理与初始化包含明确取舍，不能视为作者正式实验的确切版本。

## 代码入口

- `model/train.py`：完整模型正式训练。
- `model/evaluate.py`：加载最佳权重，保存预测并计算指标。
- `model/ConFormer.yaml`：当前主干默认配置。
- `model/`、`lib/`：模型计算、权重读取、数据与图处理及必要工具。

## 环境与数据

使用 Python 3.10 或以上版本，安装 `requirements.txt`。已验证的正式训练环境为 PyTorch 2.5.1+cu124；按机器安装匹配的 CPU／CUDA 构建，再安装其余依赖。

将发布的东京数据放在 `data/TKY/`，包含 `data.h5`（或已生成的 `data.npz`）、`external.npz`、`index.npz`、`adj.npy`。[作者数据下载入口](https://drive.google.com/drive/folders/1aHxrooo0WV3k-2u_PTDnWpTBGsbOUH6a?usp=sharing)。

当前东京任务沿用发布索引，训练／验证／测试窗口数为 6557／2186／4493，历史与预测均为 6 步，间隔 10 分钟。`external.npz` 的两个通道按事故、管制处理。大图按 `model/tokyo_link_idx.csv` 提取 1843 个路段，并按接收节点的入边列和归一化。图不写入权重，评估时须提供同一图与索引。

## 正式训练

从仓库根目录执行，使用新的结果目录。默认配置已经指向当前主干，训练采用种子 2024、批量 16、Adam 及约定的学习率日程。

```bash
python model/train.py --device cuda:0 --data-dir data/TKY --output-dir logs/tky-full-01
```

按验证损失选取 `best.pt`，同时输出 `run.log`、`protocol.json`、`train_report.json`。最大 300 轮，连续 30 轮无严格新低时早停。

## 正式评估

```bash
python model/evaluate.py --device cuda:0 --data-dir data/TKY --checkpoint logs/tky-full-01/best.pt --output-dir logs/tky-full-01-test
```

输出 `test_report.json`、`test_predictions.npz`、`protocol.json`。在原速度尺度和非零真值位置计算 MAE／RMSE／MAPE；无事件、事故、管制按原始历史标记分组，事故与管制可重叠。10／30／60 分钟对应第 1／3／6 个预测步。

训练和评估可用 `--reference-protocol` 核对已有正式训练的数据与设置。评估时可选 `--reference-dir` 复测同一权重，或选 `--baseline-dir` 比较不同权重；两者互斥，参照目录须有正式报告和逐样本预测。

## 阶段归档与研究分支

| 分支 | 职责 |
|---|---|
| `main` | 当前稳定主干，保留模型、训练与正式评估；不存放阶段复现目录或九项消融开关 |
| [`research/reproduction/stage0-main`](https://github.com/LittleZhaizhi/ConFormer/tree/research/reproduction/stage0-main) | 固定的阶段零主干及复现资料快照，保留 `reproduction/tokyo/` 的评估入口、说明与结果摘要 |
| [`research/reproduction/ablation`](https://github.com/LittleZhaizhi/ConFormer/tree/research/reproduction/ablation) | 基于同一主干的九项消融，训练与评估均可指定变体 |
| `research/stage-1-validate-candidate-representations/*` | Alameda 迁移与创新验证，未确认的改动不进入 main |

阶段零的结果、差异与证据边界见 [stage0-main 归档说明](https://github.com/LittleZhaizhi/ConFormer/blob/research/reproduction/stage0-main/reproduction/tokyo/README.md)。权重、数据、逐样本预测和训练日志保留在外部实验目录。
