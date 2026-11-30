#!/usr/bin/env python3
"""Run a bounded two-GPU pilot from an already prepared private bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback

from build_training_manifest import _write_private_json, build_manifest
from run_full_training import (
    BEAM_CONFIG,
    DATA_RELATIVE,
    Supervisor,
    _packed_state_rows,
    _panel_digest,
    _write_new_private_json,
    compare_quality,
    validate_training_result,
)
from run_molab_single_gpu_smoke import _verify_checkpoint


SIGNALS = frozenset({
    "training_entered", "inputs_verified", "cuda_verified", "batch4_update",
    "batch4_resume", "batch16_measured", "search_replay_complete",
    "failed_inputs", "failed_cuda", "failed_train", "failed_resume",
    "failed_batch16", "failed_search", "partial_deadline",
})
GPU_FIELDS = "name,memory.total,memory.used"
GPU_QUERY = ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"]
RESERVE_SECONDS = 30


def signal(value: str) -> None:
    if value not in SIGNALS:
        raise ValueError("unsupported pilot signal")
    print(f"pilot_signal={value}", flush=True)


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def band(value, buckets, above):
    return next((label for limit, label in buckets if value <= limit), above)


def emit_bands(batch: int, seconds: float, peaks: list[int | None]) -> None:
    timing = band(seconds, [(i, f"le_{i}s") for i in (1, 2, 5, 10, 30)], "gt_30s")
    print(f"pilot_timing=batch{batch}_{timing}", flush=True)
    buckets = [(i * 1024, f"le_{i}gib") for i in (4, 8, 10, 11)]
    for device, peak in enumerate(peaks):
        memory = "unavailable" if peak is None else band(peak, buckets, "over_11gib")
        print(f"pilot_peak=batch{batch}_gpu{device}_{memory}", flush=True)


def dev_cohort(dataset: dict) -> dict:
    indices, ids, roots = [], [], {}
    widths = set()
    for index, record in enumerate(dataset["panels"]["dev"]):
        width = record["state"]["n"]
        if width in widths:
            continue
        dimension, alphabet, rows = _packed_state_rows(record["state"])
        case_id = record["lineage_id"]
        indices.append(index)
        ids.append(case_id)
        roots[case_id] = {
            "panel_index": index, "dimension": dimension,
            "alphabet_id": alphabet, "start_packed_rows": rows,
        }
        widths.add(width)
    if not indices or len(ids) != len(roots):
        raise ValueError("dev cohort is empty or has duplicate IDs")
    return {"indices": indices, "case_ids": ids, "case_roots": roots,
            "digest": _panel_digest("dev", indices, ids)}


class Pilot(Supervisor):
    # The common search methods use only root, source_revision, _runner, and _run.
    # This runner uses the staged binaries and its own approved absolute deadline.
    def __init__(self, root: Path, deadline: int, revision: str):
        self.bundle = root / "bundle"
        self.root = root / "pilot"
        self.root.mkdir(mode=0o700)
        for name in ("manifests", "reports", "data"):
            (self.root / name).mkdir()
        self.source_revision = revision
        self.deadline = deadline - RESERVE_SECONDS
        self.monotonic_deadline = time.monotonic() + self.deadline - time.time()
        self.profile = self.bundle / "feature-profile.json"
        self.dataset = self.bundle / "data" / "frozen.json"
        self.environment = os.environ.copy()
        self.environment["PYTHONPATH"] = str(self.bundle / "scripts")
        for name in ("CNOT103_STAGE_PROFILE", "CNOT103_STAGE_PROFILE_PROGRESS",
                     "CNOT103_PROFILE_CHUNKS", "CNOT103_PROFILE_CHUNK_START"):
            self.environment.pop(name, None)
        self.stage_limit = None

    def remaining(self) -> float:
        return min(self.deadline - time.time(), self.monotonic_deadline - time.monotonic())

    def timeout(self, cap: float | None = None) -> float:
        remaining = self.remaining()
        if self.stage_limit is not None:
            remaining = min(remaining, self.stage_limit - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("pilot time allowance is exhausted")
        return remaining if cap is None else min(remaining, cap)

    def report_file(self, name: str, extension: str) -> Path:
        return self.root / "reports" / (name + extension)

    def _runner(self, name: str) -> Path:
        return self.bundle / "bin" / name

    def _run(self, name, command, *, state=None, json_stdout=False):
        output = self.report_file(name, ".stdout.json" if json_stdout else ".stdout.log")
        with output.open("xb") as stdout, self.report_file(name, ".stderr.log").open("xb") as stderr:
            subprocess.run(command, env=self.environment, stdout=stdout, stderr=stderr,
                           timeout=self.timeout(), check=True)
        return json.loads(output.read_text(encoding="utf-8")) if json_stdout else None

    def record_failure(self) -> None:
        with self.report_file("failures", ".private.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)

    def gpu_sample(self) -> list[tuple[str, int, int]]:
        stdout = subprocess.check_output(GPU_QUERY, text=True, stderr=subprocess.DEVNULL,
                                         timeout=self.timeout(4))
        return [(name.strip(), int(total), int(used)) for name, total, used
                in csv.reader(stdout.splitlines())]

    def validate_cuda(self) -> None:
        devices = self.gpu_sample()
        if len(devices) != 2 or any(
            not re.search(r"\brtx 3060\b", name, flags=re.I)
            or re.search(r"\bti\b", name, flags=re.I) or total < 12_000
            for name, total, _ in devices
        ):
            raise ValueError("expected two 12 GB RTX 3060 GPUs")
        command = (
            "import torch; "
            "assert torch.cuda.device_count() == 2; "
            "assert all(torch.cuda.get_device_capability(i) == (8,6) for i in range(2)); "
            "assert all('RTX 3060' in torch.cuda.get_device_name(i) and "
            "torch.cuda.get_device_properties(i).total_memory >= 12000*1024**2 "
            "for i in range(2)); "
            "assert all(torch.ones(1,device=f'cuda:{i}').item() == 1 for i in range(2))"
        )
        self._run("cuda", [sys.executable, "-c", command])
        _write_new_private_json(self.report_file("hardware", ".private.json"), {"devices": devices})

    def train(self, name: str, batch: int, start: int, end: int, target: int) -> dict:
        checkpoint_dir = self.root / f"batch{batch}-checkpoints"
        manifest = self.root / "manifests" / f"{name}.json"
        self.timeout()
        profile_bytes = self.profile.read_bytes()
        if not profile_bytes or len(profile_bytes) > (4 << 20):
            raise ValueError("staged feature profile has an invalid size")
        # The hosted stage already verified profile provenance before sealing the bundle.
        value, provenance = build_manifest(
            json.loads(profile_bytes), profile_bytes, str(self.dataset), self.dataset_sha,
            str(checkpoint_dir), resume=start != 0, attempts=end - start,
            target_attempts=target, gpu_count=2, batch_size=batch,
            checkpoint_every_attempts=target, prevalidated_device_closure_audit=True,
            require_all_updates=True,
        )
        _write_private_json(manifest, value)
        _write_private_json(manifest.with_suffix(".json.provenance.json"), provenance)
        self._run(f"validate_{name}", [str(self._runner("cnot103-validate-manifest")), str(manifest)])

        samples = []
        stopped = threading.Event()

        def sample_memory() -> None:
            while not stopped.is_set():
                try:
                    devices = self.gpu_sample()
                    if len(devices) == 2:
                        samples.append([used for _, _, used in devices])
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                stopped.wait(0.5)

        monitor = threading.Thread(target=sample_memory, daemon=True)
        monitor.start()
        started = time.monotonic()
        try:
            report = self._run(name, [str(self._runner("cnot103-train")), str(manifest)], json_stdout=True)
        finally:
            wall = time.monotonic() - started
            stopped.set()
            monitor.join(timeout=4.5)
        validate_training_result(report, start, end)
        if (report.get("dataset_sha256") != self.dataset_sha
                or report.get("run_manifest_sha256") != digest(manifest)
                or report.get("batch_size") != batch
                or report["exposure_audit"].get("audit_mode") != "prevalidated_device_one_step_closure"
                or report["start_progress"].get("accepted") != start
                or report["start_progress"].get("rejected") != 0):
            raise ValueError("training result does not bind the pinned inputs or progress")
        checkpoint = _verify_checkpoint(checkpoint_dir, report, end)
        update = report.get("update_seconds")
        if type(update) not in (int, float) or not math.isfinite(update) or update <= 0:
            raise ValueError("training result has invalid update timing")
        peaks = [max((row[i] for row in samples), default=None) for i in range(2)]
        _write_new_private_json(self.report_file(name, ".timing.private.json"), {
            "wall_seconds": wall, "update_seconds": update, "attempts": end - start,
            "checkpoint_seconds": report.get("checkpoint_seconds"),
            "nvidia_smi_memory_used_peak_mib": peaks, "samples": len(samples),
        })
        return {"manifest": manifest, "checkpoint": checkpoint, "peaks": peaks,
                "seconds_per_update": update / (end - start),
                "objective_sha256": report.get("objective_sha256")}

    def run_search_pair(self, train_manifest: Path) -> None:
        # The common supervisor expects this data filename when serializing the Hamming input.
        (self.root / DATA_RELATIVE).symlink_to(self.dataset)
        cohort = dev_cohort(json.loads(self.dataset.read_text(encoding="utf-8")))
        baseline = self._hamming_search_manifest("baseline_dev", self.dataset_sha, "dev", cohort)
        candidate = self._search_manifest("candidate_dev", train_manifest,
                                          self.report_file("batch4_resume", ".stdout.json"),
                                          "dev", cohort)
        hamming, hamming_metrics, hamming_wall = self._search(
            "baseline_dev", baseline, cohort, "dev", expected_head="hamming",
            runner_name="cnot103-hamming-search",
        )
        neural, neural_metrics, neural_wall = self._search("candidate_dev", candidate, cohort, "dev")
        comparison = compare_quality(
            hamming, neural, expected_case_ids=cohort["case_ids"],
            expected_panel_indices=cohort["indices"], expected_case_roots=cohort["case_roots"],
            expected_panel="dev", expected_panel_digest=cohort["digest"],
            expected_search=BEAM_CONFIG, baseline_receipt_pins=hamming_metrics["receipt_pins"],
            candidate_receipt_pins=neural_metrics["receipt_pins"],
            baseline_head="hamming", candidate_head="qhat",
        )
        if comparison["status"] == "invalid":
            raise ValueError("paired search failed validation")
        _write_new_private_json(self.report_file("dev_search", ".private.json"), {
            "scope": "one_dev_case_per_width_replay_smoke",
            "comparison": comparison, "hamming_wall_seconds": hamming_wall,
            "qhat_wall_seconds": neural_wall,
        })


def main() -> int:
    os.umask(0o077)
    signal("training_entered")
    phase = "failed_inputs"
    pilot = None
    try:
        root, deadline, revision = sys.argv[1:]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("invalid source revision")
        pilot = Pilot(Path(root).resolve(strict=True), int(deadline), revision)
        pilot.timeout()
        sha = (pilot.bundle / "data" / "frozen.sha256").read_text(encoding="ascii").split()[0]
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or not pilot.profile.is_file():
            raise ValueError("missing profile or dataset digest")
        pilot.dataset_sha = sha
        pilot._run("validate_data", [str(pilot._runner("cnot103-validate-data")), str(pilot.dataset), sha])
        sealed_receipt = pilot.bundle / "data" / "build.receipt.json"
        if sealed_receipt.is_file():
            receipt = json.loads(sealed_receipt.read_text(encoding="utf-8"))
            if (receipt.get("complete") is not True
                    or receipt.get("validation_status") != "rust_loader_accepted"
                    or receipt.get("dataset_sha256") != sha
                    or receipt.get("builder_source_revision") != revision
                    or receipt.get("dataset_bytes") != pilot.dataset.stat().st_size):
                raise ValueError("sealed dataset receipt differs from the requested bundle")
        _write_new_private_json(pilot.report_file("inputs", ".private.json"), {
            "source_revision": revision, "dataset_sha256": sha, "profile_sha256": digest(pilot.profile),
        })
        signal("inputs_verified")

        phase = "failed_cuda"
        pilot.validate_cuda()
        signal("cuda_verified")

        phase = "failed_train"
        first = pilot.train("batch4_fresh", 4, 0, 1, 8)
        signal("batch4_update")

        phase = "failed_resume"
        resumed = pilot.train("batch4_resume", 4, 1, 8, 8)
        if (first["objective_sha256"] != resumed["objective_sha256"]
                or first["checkpoint"]["contract_sha256"] != resumed["checkpoint"]["contract_sha256"]):
            raise ValueError("resume changed the checkpoint or objective contract")
        signal("batch4_resume")
        emit_bands(4, resumed["seconds_per_update"], resumed["peaks"])

        if pilot.remaining() >= 60:
            pilot.stage_limit = time.monotonic() + min(200, pilot.remaining() * 0.65)
            try:
                pilot.run_search_pair(resumed["manifest"])
                signal("search_replay_complete")
            except (TimeoutError, subprocess.TimeoutExpired):
                pilot.record_failure()
                signal("partial_deadline")
            except Exception:
                pilot.record_failure()
                signal("failed_search")
            finally:
                pilot.stage_limit = None
        else:
            signal("partial_deadline")

        if pilot.remaining() >= 75:
            pilot.stage_limit = time.monotonic() + min(150, pilot.remaining() / 2)
            try:
                larger = pilot.train("batch16_fresh", 16, 0, 4, 4)
                signal("batch16_measured")
                emit_bands(16, larger["seconds_per_update"], larger["peaks"])
            except (TimeoutError, subprocess.TimeoutExpired):
                pilot.record_failure()
                signal("partial_deadline")
            except Exception:
                pilot.record_failure()
                signal("failed_batch16")
            finally:
                pilot.stage_limit = None
        else:
            signal("partial_deadline")
        return 0
    except (TimeoutError, subprocess.TimeoutExpired):
        if pilot is not None:
            pilot.record_failure()
        signal("partial_deadline")
        return 1
    except Exception:
        if pilot is not None:
            pilot.record_failure()
        signal(phase)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
