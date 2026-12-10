"""Monitor independent M0/M1 jobs; print only when their state changes."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def alive(metadata):
    try:
        stat = Path(f"/proc/{metadata['pid']}/stat").read_text().rsplit(")", 1)[1].split()
        command = Path(f"/proc/{metadata['pid']}/cmdline").read_bytes().replace(b"\0", b" ")
        return (stat[0] != "Z" and str(metadata["source_dir"]).encode() in command
                and (metadata.get("start_ticks") is None or stat[19] == metadata["start_ticks"]))
    except (OSError, KeyError, IndexError):
        return False


def snapshot(job):
    metadata = read_json(job / "launcher.json")
    if not metadata:
        return {"model": job.name, "status": "waiting"}
    output = Path(metadata["trainer_output_dir"])
    progress = read_json(output / "progress.json")
    summary = read_json(output / "run_summary.json")
    if summary:
        status = "completed"
    elif progress.get("status") == "failed":
        status = "failed"
    elif alive(metadata):
        status = progress.get("status", "initializing")
    else:
        status = "failed"
    return {"model": metadata["model"], "status": status,
            "device": progress.get("device", metadata.get("device", "--")), "progress": progress,
            "test": summary.get("test"), "console_log": metadata["console_log"]}


def duration(seconds):
    if seconds is None:
        return "首轮待定"
    seconds = max(0, round(seconds))
    return f"{seconds // 60}分{seconds % 60:02d}秒"


def show(states):
    print(f"\n=== Alameda full-03 配对进度 | {datetime.now():%Y-%m-%d %H:%M:%S} ===", flush=True)
    labels = {"waiting": "待启动", "initializing": "初始化", "training": "训练中",
              "evaluating": "测试中", "completed": "已完成", "failed": "失败"}
    for state in states:
        progress = state.get("progress", {})
        epoch = progress.get("epoch", 0)
        interval = duration(progress.get("epoch_interval_seconds"))
        line = (f"[{state['model'].upper()} | {state.get('device', '--')}] "
                f"{labels.get(state['status'], state['status'])} | 第 {epoch} 轮 | 轮间隔 {interval}")
        if "validation" in progress:
            line += (f" | 训练 MAE {progress['training']['mae']:.6f}"
                     f" | 验证 MAE {progress['validation']['mae']:.6f}"
                     f" | 最佳第 {progress['best_epoch']} 轮")
        if state.get("test"):
            line += f" | 测试 MAE {state['test']['mae']:.6f} / RMSE {state['test']['rmse']:.6f}"
        print(line, flush=True)
        if state["status"] == "failed":
            print(f"  错误日志：{state['console_log']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    previous = None
    try:
        while True:
            states = [snapshot(job) for job in args.job_dirs]
            if states != previous:
                show(states)
                previous = states
            if args.once or all(state["status"] in ("completed", "failed") for state in states):
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("监控已停止；服务器后台训练继续。")


if __name__ == "__main__":
    main()
