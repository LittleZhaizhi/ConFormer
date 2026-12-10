"""Freeze this branch's runtime source, then launch one independent Linux job."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def argument(values, name, parser):
    if values.count(name) != 1:
        parser.error(f"Supply {name} exactly once after --")
    index = values.index(name)
    if index + 1 >= len(values):
        parser.error(f"Missing value for {name}")
    return values[index + 1]


def start_ticks(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("Use the school Linux SSH interpreter")
    if not args.args or args.args[0] != "--":
        parser.error("Put trainer arguments after a separate --")
    trainer_args = args.args[1:]
    output = Path(argument(trainer_args, "--output-dir", parser))
    if not output.is_absolute():
        parser.error("--output-dir must be an absolute server path")
    output = output.resolve()
    variant = argument(trainer_args, "--expect-model", parser)
    data = Path(argument(trainer_args, "--data-dir", parser))
    job = args.job_dir.resolve()
    if not data.is_absolute() or not data.is_dir():
        parser.error("Use the existing absolute server data directory")
    if job == output or job in output.parents or output in job.parents:
        parser.error("Keep launch and training directories separate")
    if output.exists():
        parser.error(f"Training directory already exists: {output}")
    if job.exists():
        parser.error(f"Job already exists; monitor it instead of launching twice: {job}")
    import yaml
    config = yaml.safe_load((ROOT / "model/XTraffic.yaml").read_text(encoding="utf-8"))
    if variant != config["model"] or config.get("architecture") != "stage0-full03-alameda":
        parser.error("Uploaded branch/config does not match this full-03 job")
    # Relative config/initialization paths would change meaning inside the snapshot.
    for name in ("--config", "--initial-backbone"):
        if name in trainer_args and not Path(argument(trainer_args, name, parser)).is_absolute():
            parser.error(f"{name} must be an absolute server path")
    job.mkdir(parents=True, exist_ok=False)
    source = job / "source"
    files = {}
    for folder in ("model", "lib"):
        for path in sorted((ROOT / folder).glob("*")):
            if path.is_file() and path.suffix in (".py", ".yaml", ".csv"):
                relative = path.relative_to(ROOT)
                target = source / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                files[relative.as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    command = [sys.executable, "-u", str(source / "model/train_xtraffic.py"), *trainer_args]
    console = job / "console.log"
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with console.open("wb") as log:
        process = subprocess.Popen(command, cwd=source, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, env=env,
                                   close_fds=True, start_new_session=True)
    metadata = {
        "pid": process.pid, "start_ticks": start_ticks(process.pid),
        "model": variant, "command": command, "source_dir": str(source),
        "device": argument(trainer_args, "--device", parser) if "--device" in trainer_args else "cuda:0",
        "trainer_output_dir": str(output), "console_log": str(console),
        "source_sha256": files, "detached_session": True,
    }
    temporary = job / "launcher.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(job / "launcher.json")
    print(f"Detached Alameda {variant.upper()} started: PID {process.pid}")
    print(f"Frozen source: {source}")
    print(f"Run: {output}")
    print(f"Monitor job: {job}")


if __name__ == "__main__":
    main()
