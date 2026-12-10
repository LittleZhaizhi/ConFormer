"""Data and model setup shared by Tokyo training and evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "model" / "ConFormer.yaml"
DATA_DIR = ROOT / "data" / "TKY"
SEED = 2024
SPLIT_COUNTS = {"train": 6557, "val": 2186, "test": 4493}


def load_config(path=CONFIG):
    return yaml.safe_load(path.read_text(encoding="utf-8"))["TKY"]


def load_tokyo(data_dir, config, log):
    from lib.data_prepare import get_dataloaders_from_index_data

    data_dir = data_dir.resolve(strict=True)
    traffic = data_dir / "data.npz"
    if not traffic.is_file():
        traffic = data_dir / "data.h5"
    data_files = [traffic, *(data_dir / name for name in ("external.npz", "adj.npy", "index.npz"))]
    for path in data_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Tokyo release file: {path}")

    with np.load(data_dir / "index.npz", allow_pickle=False) as index:
        split = {name: index[name] for name in SPLIT_COUNTS}
    for name, windows in split.items():
        if (
            windows.shape != (SPLIT_COUNTS[name], 3)
            or not np.issubdtype(windows.dtype, np.integer)
            or np.any(windows < 0)
            or not np.all(np.diff(windows, axis=1) == [config["in_steps"], config["out_steps"]])
        ):
            raise ValueError(f"Unexpected released Tokyo {name} split")

    loaders = get_dataloaders_from_index_data(
        data_dir, batch_size=config["batch_size"], tokyo_external=True,
        in_steps=config["in_steps"], out_steps=config["out_steps"], log=log,
    )
    return loaders, split, data_files


def build_model(data_dir, config, device, *, variant="full"):
    model_args = config["model_args"]
    nodes = model_args["num_nodes"]
    adjacency = np.load(data_dir / "adj.npy", allow_pickle=False)
    if adjacency.shape == (2841, 2841):
        index_path = ROOT / "model" / "tokyo_link_idx.csv"
        indices = np.loadtxt(index_path, dtype=np.intp, ndmin=1)
        if (
            indices.shape != (nodes,) or np.unique(indices).size != nodes
            or np.any(indices < 0) or np.any(indices >= adjacency.shape[0])
        ):
            raise ValueError(f"Invalid Tokyo road indices in {index_path}")
        adjacency = adjacency[np.ix_(indices, indices)]
    if adjacency.shape != (nodes, nodes) or not np.isfinite(adjacency).all():
        raise ValueError("Invalid Tokyo road adjacency")

    support = torch.from_numpy(np.asarray(adjacency, dtype=np.float32))
    # The graph convolution sums incoming edges along each receiver column.
    column_sums = support.sum(dim=0, keepdim=True)
    if not torch.isfinite(column_sums).all() or (column_sums <= 0).any():
        raise ValueError("Incoming normalization requires finite positive column sums")
    support = support / column_sums
    if config.get("architecture") != "paper-rebuild":
        raise ValueError("This archive supports only the accepted stage-zero backbone")
    from model.tky_paper import PaperConFormer

    model = PaperConFormer(**model_args, support=support, variant=variant)
    from model.tky_variants import expected_variant_parameters
    expected_parameters = expected_variant_parameters(config, variant)
    if expected_parameters is not None:
        actual_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if actual_parameters != expected_parameters:
            raise ValueError(
                f"Candidate parameter budget mismatch: expected {expected_parameters:,}, "
                f"constructed {actual_parameters:,}; check model_args before training"
            )
    return model.to(device)


def make_optimizer(model, config):
    return torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
        eps=config.get("eps", 1e-8),
    )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def record_protocol(out, mode, config, scaler, model, device, data_files, entry, config_path=CONFIG):
    architecture = config.get("architecture", "dual-axis")
    sources = [
        config_path.resolve(), ROOT / "model/ConFormer.py", ROOT / "model/tky_dual_axis.py",
        ROOT / "model/tokyo.py", ROOT / "model/tokyo_link_idx.csv",
        ROOT / "lib/data_prepare.py", ROOT / "lib/utils.py", entry.resolve(),
    ]
    if architecture == "paper-rebuild":
        sources.extend([ROOT / "model/tky_paper.py", ROOT / "model/checkpoint.py", ROOT / "model/tky_variants.py"])

    protocol = {
        "architecture": architecture,
        "variant": getattr(model, "variant", "full"),
        "mode": mode,
        "seed": SEED,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "normalize_incoming": True,
        "config": config,
        "split_counts": SPLIT_COUNTS,
        "training_scaler": {"mean": float(scaler.mean), "std": float(scaler.std)},
        "sources_sha256": {
            (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(): file_digest(path)
            for path in sources
        },
        "data_sha256": {str(path): file_digest(path) for path in data_files},
    }
    write_json(out / "protocol.json", protocol)
    return protocol


def check_training_reference(protocol, reference_path):
    """Require the same data, scaler and non-architecture settings as the formal run."""
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    for key in ("seed", "split_counts", "normalize_incoming"):
        if protocol[key] != reference[key]:
            raise ValueError(f"Reference protocol differs: {key}")
    for key in ("mean", "std"):
        if not np.isclose(protocol["training_scaler"][key], reference["training_scaler"][key],
                          rtol=1e-7, atol=1e-7):
            raise ValueError(f"Reference scaler differs: {key}")
    reference_data = {Path(path).name: digest for path, digest in reference["data_sha256"].items()}
    current_data = {Path(path).name: digest for path, digest in protocol["data_sha256"].items()}
    if reference_data != current_data:
        raise ValueError("Reference Tokyo data file fingerprints differ")
    for key, value in reference["config"].items():
        if key not in ("architecture", "model_args", "expected_trainable_parameters") and protocol["config"].get(key) != value:
            raise ValueError(f"Reference training setting differs: {key}")


def device_for(name):
    device = torch.device(name)
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device {device} is not available")
    return device
