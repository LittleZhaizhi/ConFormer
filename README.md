# ConFormer 事故感知交通预测复现与研究

## 阶段零：full-03 九项消融

本仓库维护从论文与作者公开代码重建的东京 ConFormer。当前采用 `full-03`：六类嵌入各 16 维，1 个同时包含空间、时间注意力与前馈的完整块，528,278 个可训练参数。图条件保留六个历史时刻，并接入 K/V 与条件调节。

原论文与公开代码来自 [Dreamzz5/ConFormer](https://github.com/Dreamzz5/ConFormer)。本地宽度、层数、图处理和初始化取舍均有实验边界，不能视为作者表 2／表 4 的确切运行版本。M1 等未确认创新尚未进入主干。

## 分支用途

| 分支 | 用途 |
|---|---|
| `main` | 当前已验证的稳定完整模型；本次采用 full-03，默认入口只训练完整模型 |
| `research/reproduction/stage0-main` | 阶段零稳定主干快照，本次与 main 同一提交，后续保持固定 |
| `research/reproduction/ablation` | 同一主干与九项消融，使用 `--variant` 指定变体 |
| `research/stage-1-validate-candidate-representations/*` | Alameda 迁移与创新研究，尚未并入 main |

## 环境与数据

使用 Python 3.10 或以上版本，安装 `requirements.txt`。正式服务器为 PyTorch 2.5.1+cu124；按机器安装匹配的 PyTorch CPU／CUDA 构建，再安装其余依赖。归档前的本地兼容核验不等于重新完成正式东京评估。

将发布的东京数据放在 `data/TKY/`，包含 `data.h5`（或已生成的 `data.npz`）、`external.npz`、`index.npz`、`adj.npy`。[作者数据下载入口](https://drive.google.com/drive/folders/1aHxrooo0WV3k-2u_PTDnWpTBGsbOUH6a?usp=sharing)。

本代码沿用发布索引：训练／验证／测试窗口数为 6557／2186／4493，历史及预测均为 6 步，采样间隔 10 分钟。`external.npz` 两个通道按事故、管制处理；节点图必要时用 `model/tokyo_link_idx.csv` 提取 1843 个路段，按接收节点的入边列和归一化。图未写入权重，复跑必须提供相同图与索引。

## 正式训练

从仓库根目录执行；结果目录必须是新目录。默认配置为 `model/ConFormer.yaml`，已固定为 full-03，沿用种子 2024、批量 16、Adam、学习率日程及选模协议。

```bash
python model/train.py --variant no-accident --device cuda:0 --data-dir data/TKY --output-dir logs/tky-no-accident-01
```

训练按验证损失选 `best.pt`，写入 `run.log`、`protocol.json`、`train_report.json`。最大 300 轮、连续 30 轮无严格新低时早停；不改变原有早停规则。

## 正式评估

```bash
python reproduction/tokyo/evaluate.py --variant no-accident --device cuda:0 --data-dir data/TKY --checkpoint logs/tky-no-accident-01/best.pt --output-dir logs/tky-no-accident-01-test
```

输出 `test_report.json`、`test_predictions.npz`、`protocol.json`。MAE／RMSE／MAPE 在原速度尺度、非零真值位置计算；无事件／事故／管制按原始历史标记分组，事故与管制可重叠。10／30／60 分钟分别对应第 1／3／6 个预测步。

可用 `--reference-protocol` 指向正式训练协议以核对数据和设置；评估时 `--reference-dir` 复测同一权重，`--baseline-dir` 比较不同权重，两者互斥，参照目录都须有报告与逐样本预测。完整命令与变体边界见 [东京归档说明](reproduction/tokyo/README.md)。

## 阶段零结果与限制

完整模型训练 300 轮，最佳第 284 轮；表 2 三个时距的 MAE／RMSE 共六项均在本地约定的相对 5% 门槛内，最大相对偏差约 0.799%。MAPE 分别高出论文 5.141／6.241／6.619 个百分点，未解决。

| 六步全测试集 | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| full-03 | 6.41464 | 10.20035 | 29.25810% |

九项新消融均已完成正式评估，分别减自己的 full-03 基准；旧双轴版结果不混用。[高精度结果汇总](reproduction/tokyo/stage0_results.json)记录完整模型与九项四范围三指标、权重指纹及来源。九项数据来自用户回传的完整评估控制台，训练报告／最佳轮次与原始预测仍待独立补齐；单种子观察不能当成稳定机制结论。

归档只保留训练、正式评估及必要依赖；短跑、诊断、启动调度、补跑和监控工具不进入这三条分支的当前文件树。权重、原始数据、逐样本预测与完整日志保留在外部实验目录。
