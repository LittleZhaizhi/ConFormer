# Alameda M1：阶段零 full-03 主干上的独立训练

本分支从 main `28dd170` 接入已经确认的 16 维、1 个完整块、双轴注意力、逐历史时刻图条件与 GLN。东京核心源文件保持原样；Alameda 适配在 `model/xtraffic_backbone.py`，不加载东京或旧 Alameda 的训练权重。

本分支只使用 M1 的事件编码。521 节点、12+12 步、5 分钟采样、原事件—节点映射、70/15/15 划分、训练尺度、固定图列归一化及全区域 MAE 选模沿用原阶段一。Alameda 没有独立管制序列，`reg_embedding_dim=0`；事件编号广播到 12 个历史时刻，不伪造事件发生时刻。

事件表为 `7 × 16`，总参数为 `363,324`。这不是东京 528,278 参数的任务；节点数、历史长度和输入通道改变后参数量相应变化。

## 顺序与入口

1. 配置与真实数据验收：`reproduction/xtraffic/verify.py`。
2. 服务器后台正式启动：`reproduction/xtraffic/launch_xtraffic_detached.py --job-dir <新启动目录> -- --data-dir <Alameda绝对路径> --device cuda:1 --expect-model m1 --seed 2024 --batch-size 16 --max-epochs 100 --patience 15 --output-dir <新训练目录>`。
3. 只开一个监控：`reproduction/xtraffic/watch_xtraffic_detached.py --job-dirs <M0启动目录> <M1启动目录>`。10 秒读取一次，只有状态／轮次变化才打印，分别显示两项和最近两轮间隔。停止监控不终止训练。
4. 训练自动加载本次验证最佳权重并测试，生成 `run_summary.json` 与 `test_predictions.npz`。配对与分组用 `model/compare_xtraffic_runs.py`，可用 `--output-json` 保存新结果文件。

启动器将当前分支源码复制到启动目录 `source/` 后脱离 SSH 会话运行。之后在原工作区切另一分支并覆盖部署 `/data/zhuxu/ConFormer-pycharm`，不会改变已启动任务的源码。重连只运行监控；不要重复启动相同目录。机器重启、进程被杀或程序报错仍会停止任务；当前 best.pt 只存模型，不承诺断点续训。

M0/M1 各自按种子初始化，不依赖对方运行目录；共同主干初始化与重叠轮次样本顺序由配对脚本检查。旧主干结果保留为历史，不能冒充此次 full-03 配对的结果。完整 PyCharm 字段和固定服务器路径在研究笔记中登记。
