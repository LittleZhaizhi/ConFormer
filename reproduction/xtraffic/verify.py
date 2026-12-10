"""Use the branch's formal trainer for one real-data epoch, then verify artifacts."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expect-model", choices=("m0", "m1"), required=True)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--debug-cuda", action="store_true", help="Synchronize CUDA calls to locate the first failing operation")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    child_env = os.environ.copy()
    if args.debug_cuda:
        child_env["CUDA_LAUNCH_BLOCKING"] = "1"
        child_env["TORCH_SHOW_CPP_STACKTRACES"] = "1"
    result = subprocess.run([
        sys.executable, "-u", str(ROOT / "model/train_xtraffic.py"),
        "--data-dir", str(args.data_dir.resolve()), "--device", args.device,
        "--expect-model", args.expect_model, "--seed", str(args.seed),
        "--batch-size", "16", "--max-epochs", "1", "--patience", "15",
        "--output-dir", str(output),
    ], cwd=ROOT, env=child_env)
    if result.returncode:
        raise SystemExit(result.returncode)
    import numpy as np
    import torch
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    weights = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    expected_table = [2 if args.expect_model == "m0" else 7, 16]
    if list(weights["acc_embedding.weight"].shape) != expected_table:
        raise ValueError("Unexpected event embedding table")
    if len(summary["epochs"]) != 1 or summary["model"] != args.expect_model:
        raise ValueError("Expected exactly one complete epoch of this branch")
    with np.load(output / "test_predictions.npz", allow_pickle=False) as saved:
        shape = list(saved["predictions"].shape)
        if saved["predictions"].shape != saved["targets"].shape or not np.isfinite(saved["predictions"]).all():
            raise ValueError("Invalid prediction archive")
        expected_shape = [12, summary["protocol"]["data_config"]["model_args"]["num_nodes"], 1]
        if shape[1:] != expected_shape:
            raise ValueError(f"Unexpected prediction shape: {shape}")
    report = {"passed": True, "model": args.expect_model, "event_table": expected_table,
              "prediction_shape": shape, "trainable_parameters": summary["trainable_parameters"],
              "initial_backbone_sha256": summary["initial_backbone_sha256"],
              "test": summary["test"], "scope": "one epoch, validation selection, best-weight reload and test export"}
    (output / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("PASS full-03 Alameda smoke:", report)


if __name__ == "__main__":
    main()
