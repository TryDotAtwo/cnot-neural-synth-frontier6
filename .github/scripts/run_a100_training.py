#!/usr/bin/env python3
"""Run native CNOT training on one already-provisioned Linux node with 8 A100s."""

from __future__ import annotations

import argparse
from contextlib import suppress
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
from uuid import uuid4

sys.dont_write_bytecode = True
from build_training_manifest import _write_private_json

DEVICES = list(range(8))
BATCH = 64
TRAIN_ROWS = 10_000
EPOCHS = 100
TARGET = EPOCHS * TRAIN_ROWS // BATCH
PILOT = (TRAIN_ROWS + BATCH - 1) // BATCH
CHECKPOINT_INTERVAL = 1024
MODEL_PARAMETERS = 136_421_807
RUN_SCHEMA = "cnot103_a100_training_v1"
HEX_SHA = re.compile(r"[0-9a-f]{64}")
SOURCE_SHA = re.compile(r"[0-9a-f]{40}")
BUILD_BINS = ("cnot103-train", "cnot103-validate-manifest", "cnot103-validate-data")
DISABLED_ENV = (
    "CNOT103_PROFILE_CHUNKS", "CNOT103_PROFILE_CHUNK_START",
    "CNOT103_STAGE_PROFILE", "CNOT103_STAGE_PROFILE_PROGRESS",
)
GPU_PROBE = """
import json
from pathlib import Path
import time
from uuid import UUID
import torch
from torch.cuda import nccl

if torch.__version__.split("+")[0] != "2.9.0" or torch.version.cuda != "12.8":
    raise RuntimeError("A100 launcher requires PyTorch 2.9.0 + CUDA 12.8")
if torch.cuda.device_count() != 8 or "sm_80" not in torch.cuda.get_arch_list():
    raise RuntimeError("expected eight visible devices and an SM80-enabled PyTorch build")
devices = []
for index in range(8):
    p = torch.cuda.get_device_properties(index)
    if ("A100" not in p.name or "MIG" in p.name or (p.major, p.minor) != (8, 0)
            or p.total_memory < 38 * (1 << 30)):
        raise RuntimeError("expected eight full A100s (40 or 80 GB)")
    device_uuid = str(p.uuid)
    if not device_uuid.startswith("GPU-"):
        device_uuid = "GPU-" + str(UUID(bytes=bytes(p.uuid.bytes)))
    devices.append({"ordinal": index, "name": p.name, "total_memory": p.total_memory,
                    "uuid": device_uuid})
# Exercise the same single-process NCCL reduce and broadcast used by the trainer.
tensors = [torch.full((1024,), i + 1., device=f"cuda:{i}") for i in range(8)]
if not nccl.is_available(tensors):
    raise RuntimeError("PyTorch NCCL is unavailable")
nccl.reduce(tensors)
nccl.broadcast(tensors)
for index, values in enumerate(tensors):
    torch.cuda.synchronize(index)
    if not bool((values == 36.).all().item()):
        raise RuntimeError("NCCL reduce/broadcast result is incorrect")
del tensors
# Measure the actual full-gradient exchange size; keep this outside training.
buffers = [torch.zeros((136_421_807,), dtype=torch.float32, device=f"cuda:{i}") for i in range(8)]
def exchange():
    nccl.reduce(buffers)
    nccl.broadcast(buffers)
    for index in range(8):
        torch.cuda.synchronize(index)
exchange()
measurements = []
for _ in range(3):
    start = time.monotonic()
    exchange()
    measurements.append(time.monotonic() - start)
del buffers
torch.cuda.empty_cache()
print(json.dumps({"devices": devices, "nccl": nccl.version(), "torch": torch.__version__,
                  "model_exchange_seconds": measurements,
                  "torch_lib": str(Path(torch.__file__).resolve().parent / "lib")}))
"""


class LaunchError(RuntimeError):
    pass


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise LaunchError("invalid JSON object")
    return value


def sampled_vram(path: Path, devices: list[dict[str, Any]]) -> dict[str, Any]:
    peaks: dict[str, int] = {}
    try:
        with path.open(newline="") as fp:
            for row in csv.reader(fp):
                if len(row) != 3:
                    continue
                _, gpu, mib = (value.strip() for value in row)
                if mib.isdecimal():
                    peaks[gpu] = max(peaks.get(gpu, 0), int(mib))
    except (OSError, UnicodeError, csv.Error):
        pass
    ordered = [peaks.get(device["uuid"]) for device in devices]
    return {
        "status": "sampled" if all(value is not None for value in ordered) else "incomplete",
        "peak_mib_by_cuda_ordinal": ordered,
    }


def progress_is(progress: Any, count: int) -> bool:
    expected = {"attempted": count, "accepted": count, "rejected": 0}
    return isinstance(progress, dict) and all(
        type(progress.get(key)) is int and progress[key] == value
        for key, value in expected.items()
    )


def checkpoint_progress(directory: Path) -> tuple[int, dict[str, Any] | None]:
    latest = directory / "last.json"
    if not latest.exists():
        if directory.exists() and any(directory.iterdir()):
            raise LaunchError("checkpoint directory has files but no last.json")
        return 0, None
    checkpoint = read_json(latest)
    progress = checkpoint.get("progress")
    count = progress.get("attempted") if isinstance(progress, dict) else None
    filename = checkpoint.get("file")
    digest = checkpoint.get("sha256")
    if (
        type(count) is not int or not 1 <= count <= TARGET
        or not progress_is(progress, count)
        or not isinstance(digest, str) or not HEX_SHA.fullmatch(digest)
        or not isinstance(filename, str) or Path(filename).name != filename
        or not (directory / filename).is_file()
    ):
        raise LaunchError("checkpoint pointer or full-batch progress is invalid")
    # The native resume path verifies the blob against this digest before training.
    return count, checkpoint


def check_training_report(
    report: dict[str, Any], manifest_path: Path, dataset_sha: str,
    checkpoint_dir: Path, start: int, end: int,
) -> None:
    actual, checkpoint = checkpoint_progress(checkpoint_dir)
    audit = report.get("exposure_audit")
    if (
        report.get("schema") != "cnot103_training_result_v1"
        or report.get("run_manifest_sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        or report.get("dataset_sha256") != dataset_sha
        or report.get("batch_size") != BATCH or report.get("cuda_devices") != DEVICES
        or report.get("train_rows") != TRAIN_ROWS
        or report.get("model_parameters") != MODEL_PARAMETERS
        or report.get("feature_model_inputs") != 102
        or report.get("training_runtime") != "cuda_qhat_sampled_bellman_v1"
        or not progress_is(report.get("start_progress"), start)
        or not progress_is(report.get("end_progress"), end)
        or not isinstance(audit, dict) or audit.get("strict_unseen") is not True
        or audit.get("audit_mode") != "prevalidated_device_one_step_closure"
        or actual != end or checkpoint != report.get("checkpoint")
    ):
        raise LaunchError("native report does not match the full-model training contract")


def bind_contract(path: Path, contract: dict[str, Any], has_checkpoint: bool) -> None:
    if path.exists():
        if read_json(path) != contract:
            raise LaunchError("source, inputs, device mode or fixed training contract changed")
    elif has_checkpoint:
        raise LaunchError("existing checkpoint lacks the A100 run contract")
    else:
        _write_private_json(path, contract)


class Runner:
    def __init__(self, log_dir: Path, seconds: float, env: dict[str, str], lock_fds: tuple[int, ...] = ()):
        self.log_dir = log_dir
        self.deadline = time.monotonic() + seconds
        self.env = env
        self.lock_fds = lock_fds
        self.stage = "initializing"

    def run(
        self, stage: str, argv: list[str | Path], *,
        max_seconds: float | None = None, sample_vram: bool = False,
    ) -> tuple[Path, float]:
        self.stage = stage
        stdout = self.log_dir / f"{stage}.stdout"
        stderr = self.log_dir / f"{stage}.stderr"
        start = time.monotonic()
        timeout = self.deadline - start
        if max_seconds is not None:
            timeout = min(timeout, max_seconds)
        if timeout <= 0:
            raise LaunchError("time limit exhausted")
        print(f"a100_training_stage={stage}", flush=True)
        with stdout.open("xb") as out, stderr.open("xb") as err:
            monitor = None
            try:
                if sample_vram:
                    with (self.log_dir / f"{stage}.vram.csv").open("xb") as vram:
                        monitor = subprocess.Popen(
                            ["nvidia-smi", "--query-gpu=timestamp,uuid,memory.used",
                             "--format=csv,noheader,nounits", "--loop-ms=1000"],
                            stdout=vram, stderr=err, start_new_session=True,
                        )
                with subprocess.Popen(
                    argv, env=self.env, stdout=out, stderr=err, start_new_session=True,
                    pass_fds=self.lock_fds,
                ) as child:
                    try:
                        status = child.wait(timeout=max(0, timeout - (time.monotonic() - start)))
                    except BaseException:
                        stop_process_group(child)
                        raise
            finally:
                if monitor is not None:
                    stop_process_group(monitor)
        if status != 0:
            raise LaunchError("subprocess returned a failure")
        return stdout, time.monotonic() - start


def stop_process_group(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def train(
    runner: Runner, trainer: Path, base: dict[str, Any], dataset_sha: str,
    checkpoint_dir: Path, mode: str, start: int,
) -> list[dict[str, Any]]:
    intervals = []
    ends = (PILOT, PILOT + 1)
    if mode == "full":
        ends = (*ends, TARGET)
    if mode == "pilot" and start > PILOT + 1:
        raise LaunchError("checkpoint already exceeds the pilot; use full")
    for end in ends:
        if start >= end:
            continue
        manifest = {
            **base, "resume": start > 0,
            "training": {**base["training"], "attempts": end - start},
        }
        manifest_path = runner.log_dir / f"training-{end}.json"
        _write_private_json(manifest_path, manifest)
        path, elapsed = runner.run(
            f"train_to_{end}", [trainer, manifest_path], sample_vram=True,
        )
        report = read_json(path)
        check_training_report(report, manifest_path, dataset_sha, checkpoint_dir, start, end)
        timings = [report.get(key) for key in ("total_seconds", "update_seconds", "checkpoint_seconds")]
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in timings):
            raise LaunchError("native timing fields are invalid")
        native_total, update, checkpoint = timings
        if update <= 0 or native_total < update + checkpoint:
            raise LaunchError("native timing fields are inconsistent")
        interval = {
            "start": start, "end": end, "wall_seconds": elapsed,
            "update_seconds": update, "checkpoint_seconds": checkpoint,
            "setup_and_finalize_seconds": max(0, elapsed - update - checkpoint),
        }
        _write_private_json(runner.log_dir / f"interval-{end}.json", interval)
        intervals.append(interval)
        start = end
    return intervals


def prepare_and_train(args: argparse.Namespace, runner: Runner, repo: Path) -> None:
    invoked = time.monotonic()
    env = runner.env
    source, _ = runner.run("source", ["git", "-C", repo, "rev-parse", "HEAD"])
    dirty, _ = runner.run("source_status", ["git", "-C", repo, "status", "--porcelain"])
    if source.read_text().strip() != args.source_sha or dirty.read_bytes():
        raise LaunchError("source checkout is dirty or differs from the pin")

    # Snapshot the small profile so the verified bytes are also what the builder reads.
    profile = runner.log_dir / "feature-profile.json"
    with args.profile.open("rb") as source_file:
        profile_bytes = source_file.read((4 << 20) + 1)
    if len(profile_bytes) > 4 << 20 or hashlib.sha256(profile_bytes).hexdigest() != args.profile_sha256:
        raise LaunchError("feature profile size or digest mismatch")
    profile.write_bytes(profile_bytes)

    checkpoint_dir = args.run_dir / "checkpoints"
    start, _ = checkpoint_progress(checkpoint_dir)
    base_path = runner.log_dir / "base-manifest.json"
    runner.run("manifest", [
        sys.executable, repo / ".github/scripts/build_training_manifest.py",
        "--profile", profile, "--dataset-path", args.dataset, "--dataset-sha256", args.dataset_sha256,
        "--checkpoint-dir", checkpoint_dir, "--gpu-count", "8", "--batch-size", str(BATCH),
        "--target-attempts", str(TARGET), "--attempts", "1",
        "--checkpoint-every-attempts", str(CHECKPOINT_INTERVAL),
        "--prevalidated-device-closure-audit", "--require-all-updates", "--output", base_path,
    ])
    base = read_json(base_path)

    runner.run("topology", ["nvidia-smi", "topo", "-m"], max_seconds=30)
    probe_path, _ = runner.run("nccl_preflight", [sys.executable, "-c", GPU_PROBE], max_seconds=120)
    gpu = read_json(probe_path)
    contract = {
        "schema": RUN_SCHEMA, "source_sha": args.source_sha, "profile_sha256": args.profile_sha256,
        "base_manifest_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "devices": [{key: value for key, value in device.items() if key != "uuid"} for device in gpu["devices"]],
        "torch": gpu["torch"], "nccl": gpu["nccl"],
    }
    bind_contract(args.run_dir / "run-contract.json", contract, start > 0)

    if args.prebuilt_bin_dir is None:
        # torch-sys 0.22 chooses python/python3 from PATH independently of PYTHON.
        python_dir = Path(sys.executable).parent
        env["PATH"] = os.pathsep.join((str(python_dir), env.get("PATH", os.defpath)))
        if (python_dir / "python").is_file():
            env["VIRTUAL_ENV"] = sys.prefix
            python_name = "python"
        else:
            env.pop("VIRTUAL_ENV", None)
            python_name = "python3"
        tch_python, _ = runner.run("torch_build_interpreter", [
            python_name, "-c",
            "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent / 'lib')",
        ], max_seconds=30)
        if tch_python.read_text().strip() != gpu["torch_lib"]:
            raise LaunchError("torch-sys would import a different PyTorch")
        nvcc = shutil.which(env.get("CUDACXX", "nvcc"), path=env.get("PATH"))
        if nvcc is None:
            raise LaunchError("nvcc is missing")
        runner.run("nvcc_version", [nvcc, "--version"], max_seconds=30)
        torch_lib = Path(gpu["torch_lib"])
        cuda = Path(env.get("CUDAToolkit_ROOT") or env.get("CUDA_HOME") or Path(nvcc).resolve().parent.parent)
        if not (torch_lib / "libtorch_cuda.so").is_file():
            raise LaunchError("CUDA LibTorch is missing")
        for key in ("LIBTORCH", "LIBTORCH_BYPASS_VERSION_CHECK", "CMAKE_CUDA_COMPILER"):
            env.pop(key, None)
        env.update({
            "CARGO_TARGET_DIR": str(args.cargo_target_dir), "PYTHON": sys.executable,
            "LIBTORCH_USE_PYTORCH": "1", "CNOT103_CUDA_ARCHITECTURES": "80",
            "TORCH_CUDA_ARCH_LIST": "8.0", "CUDA_HOME": str(cuda),
            "CUDAToolkit_ROOT": str(cuda), "CUDA_TOOLKIT_ROOT_DIR": str(cuda),
            "CUDACXX": nvcc,
            "LD_LIBRARY_PATH": os.pathsep.join(filter(None, (
                str(torch_lib), str(cuda / "lib64"), env.get("LD_LIBRARY_PATH"),
            ))),
        })
    else:
        torch_lib = Path(gpu["torch_lib"])
        cuda_lib = Path(env.get("CUDA_HOME", "/usr/local/cuda")) / "lib64"
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
            str(torch_lib), str(cuda_lib), env.get("LD_LIBRARY_PATH"),
        )))

    # The hosted pilot binds the release binaries when it verifies the staged bundle.
    if args.prebuilt_bin_dir is None:
        # Use Cargo's own tracking for source builds, including warm targets.
        build = ["cargo", "build", "--release", "--locked", "--features", "cuda",
                 "--manifest-path", repo / "native/Cargo.toml"]
        for name in BUILD_BINS:
            build.extend(("--bin", name))
        runner.run("build_sm80", build)
        release = args.cargo_target_dir / "release"
    else:
        release = args.prebuilt_bin_dir
        if any(not (release / name).is_file() or not os.access(release / name, os.X_OK)
               for name in BUILD_BINS):
            raise LaunchError("staged release binaries are missing or not executable")
    runner.run("dataset_validation", [
        release / "cnot103-validate-data", args.dataset, args.dataset_sha256,
    ])
    runner.run("feature_validation", [release / "cnot103-validate-manifest", base_path])

    # About 1.64 GB of FP32 weights/moments per immutable checkpoint before audit
    # state. Reserve space for the scheduled checkpoints and an atomic write.
    remaining = (PILOT + 1 if args.mode == "pilot" else TARGET) - start
    if remaining > 0:
        estimated_files = (remaining + CHECKPOINT_INTERVAL - 1) // CHECKPOINT_INTERVAL + 3
        if shutil.disk_usage(args.run_dir).free < estimated_files * (3 << 30):
            raise LaunchError("insufficient free space for scheduled checkpoints")

    setup_seconds = time.monotonic() - invoked
    intervals = train(
        runner, release / "cnot103-train", base, args.dataset_sha256,
        checkpoint_dir, args.mode, start,
    )
    for interval in intervals:
        samples = runner.log_dir / f"train_to_{interval['end']}.vram.csv"
        interval["vram"] = sampled_vram(samples, gpu["devices"])
    end, last = checkpoint_progress(checkpoint_dir)
    expected_end = PILOT + 1 if args.mode == "pilot" else TARGET
    if end != expected_end:
        raise LaunchError("run did not reach the requested milestone")
    if not intervals:
        with (checkpoint_dir / last["file"]).open("rb") as blob:
            if hashlib.file_digest(blob, "sha256").hexdigest() != last["sha256"]:
                raise LaunchError("completed run checkpoint digest mismatch")
    result = {
        "schema": RUN_SCHEMA, "mode": args.mode, "accepted_updates": end,
        "accepted_examples": end * BATCH, "target_updates": TARGET,
        "target_examples": EPOCHS * TRAIN_ROWS, "checkpoint": last, "intervals": intervals,
        "launcher_setup_seconds": setup_seconds,
        "launcher_wall_seconds": time.monotonic() - invoked,
    }
    if intervals and intervals[0]["start"] == 0 and intervals[0]["end"] == PILOT:
        pilot = intervals[0]
        result["pilot_wall_seconds"] = pilot["wall_seconds"]
        result["pilot_examples_per_update_second"] = PILOT * BATCH / pilot["update_seconds"]
        if len(intervals) > 1:
            resume = intervals[1]
            remaining = TARGET - resume["end"]
            full_run_checkpoints = (remaining + CHECKPOINT_INTERVAL - 1) // CHECKPOINT_INTERVAL
            result["projected_training_seconds"] = (
                setup_seconds + pilot["wall_seconds"] + resume["wall_seconds"]
                + remaining * pilot["update_seconds"] / PILOT
                + full_run_checkpoints * max(pilot["checkpoint_seconds"], resume["checkpoint_seconds"])
            )
    _write_private_json(runner.log_dir / "result.json", result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--profile-sha256", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    binaries = parser.add_mutually_exclusive_group()
    binaries.add_argument("--cargo-target-dir", type=Path)
    binaries.add_argument("--prebuilt-bin-dir", type=Path)
    parser.add_argument("--time-limit-seconds", required=True, type=int)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    if sys.platform != "linux" or sys.version_info < (3, 11):
        parser.error("requires a Linux A100 node with Python 3.11 or later")
    if (
        args.time_limit_seconds <= 0 or not SOURCE_SHA.fullmatch(args.source_sha)
        or not HEX_SHA.fullmatch(args.dataset_sha256) or not HEX_SHA.fullmatch(args.profile_sha256)
    ):
        parser.error("positive time limit and lowercase source/input digests are required")
    args.dataset = args.dataset.resolve()
    args.profile = args.profile.resolve()
    args.run_dir = args.run_dir.resolve()
    args.cargo_target_dir = (args.cargo_target_dir or args.run_dir / "cargo-target").resolve()
    if args.prebuilt_bin_dir is not None:
        args.prebuilt_bin_dir = args.prebuilt_bin_dir.resolve()
    if any(path.is_relative_to(repo) for path in (args.run_dir, args.cargo_target_dir)):
        parser.error("keep run output and the Cargo target outside the source checkout")
    os.umask(0o077)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    import fcntl

    args.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    node_lock = Path("/tmp") / f"cnot103-eight-a100-{os.getuid()}.lock"
    node_fd = os.open(node_lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(node_fd, "r+") as node, (args.run_dir / ".launch.lock").open("a") as lock:
        try:
            for held in (node, lock):
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("a100_training=already_running")
            return 1
        log_dir = args.run_dir / "invocations" / uuid4().hex
        log_dir.mkdir(mode=0o700, parents=True)
        env = {k: v for k, v in os.environ.items() if k not in DISABLED_ENV}
        runner = Runner(log_dir, args.time_limit_seconds, env, (node.fileno(), lock.fileno()))
        try:
            prepare_and_train(args, runner, repo)
        except (LaunchError, OSError, ValueError, KeyError, subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            with (log_dir / "failure.private.txt").open("w") as out:
                out.write(f"{runner.stage}: {error}\n")
            print(f"a100_training=failed; stage={runner.stage}")
            return 1
        print(f"a100_training={args.mode}_complete")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
