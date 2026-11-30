import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from build_training_manifest import _self_test_profile, _write_private_json, build_manifest
from run_a100_training import (
    BATCH, CHECKPOINT_INTERVAL, DEVICES, MODEL_PARAMETERS, PILOT, TARGET,
    LaunchError, bind_contract, checkpoint_progress, sampled_vram, train,
)


class NativeFixture:
    def __init__(self, directory, checkpoint_dir, dataset_sha, stale_report=False):
        self.log_dir = directory
        self.checkpoint_dir = checkpoint_dir
        self.dataset_sha = dataset_sha
        self.stale_report = stale_report
        self.manifests = []

    def run(self, stage, argv, *, sample_vram):
        binary, manifest_path = argv
        assert binary.name == "cnot103-train" and sample_vram
        body = manifest_path.read_bytes()
        manifest = json.loads(body)
        self.manifests.append(manifest)
        start, _ = checkpoint_progress(self.checkpoint_dir)
        end = start + manifest["training"]["attempts"]
        progress = lambda count: {"attempted": count, "accepted": count, "rejected": 0}
        self.checkpoint_dir.mkdir(exist_ok=True)
        payload = str(end).encode()
        filename = f"attempt-{end}.ckpt"
        (self.checkpoint_dir / filename).write_bytes(payload)
        checkpoint = {
            "file": filename, "sha256": hashlib.sha256(payload).hexdigest(),
            "progress": progress(end),
        }
        _write_private_json(self.checkpoint_dir / "last.json", checkpoint)
        report_path = self.log_dir / f"{stage}.result.json"
        _write_private_json(report_path, {
            "schema": "cnot103_training_result_v1",
            "run_manifest_sha256": ("0" * 64 if self.stale_report else hashlib.sha256(body).hexdigest()),
            "dataset_sha256": self.dataset_sha, "batch_size": BATCH, "cuda_devices": DEVICES,
            "train_rows": 10_000, "model_parameters": MODEL_PARAMETERS, "feature_model_inputs": 102,
            "training_runtime": "cuda_qhat_sampled_bellman_v1",
            "start_progress": progress(start), "end_progress": progress(end),
            "exposure_audit": {"strict_unseen": True, "audit_mode": "prevalidated_device_one_step_closure"},
            "checkpoint": checkpoint, "total_seconds": 5, "update_seconds": 2, "checkpoint_seconds": 1,
        })
        return report_path, 6


class A100LaunchTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.checkpoint = self.directory / "checkpoints"
        self.dataset_sha = "b" * 64
        profile = _self_test_profile()
        self.base, provenance = build_manifest(
            profile, json.dumps(profile).encode(), "/fixture/train.json", self.dataset_sha,
            str(self.checkpoint), False, attempts=1, target_attempts=TARGET,
            gpu_count=8, batch_size=BATCH, checkpoint_every_attempts=CHECKPOINT_INTERVAL,
            prevalidated_device_closure_audit=True, require_all_updates=True,
        )
        canonical = (json.dumps(self.base, indent=2, sort_keys=True) + "\n").encode()
        self.assertEqual(provenance["manifest_sha256"], hashlib.sha256(canonical).hexdigest())

    def test_pilot_and_full_resume_use_one_sampler_schedule(self):
        runner = NativeFixture(self.directory, self.checkpoint, self.dataset_sha)
        exe = self.directory / "cnot103-train"
        pilot = train(runner, exe, self.base, self.dataset_sha, self.checkpoint, "pilot", 0)
        start, _ = checkpoint_progress(self.checkpoint)
        self.assertEqual(start, 158)
        self.assertEqual([m["resume"] for m in runner.manifests], [False, True])
        self.assertEqual([m["training"]["attempts"] for m in runner.manifests], [157, 1])
        self.assertEqual(pilot[0]["setup_and_finalize_seconds"], 3)
        full = train(runner, exe, self.base, self.dataset_sha, self.checkpoint, "full", start)
        self.assertEqual(full[0]["end"], 15_625)
        self.assertEqual(full[0]["end"] * BATCH, 1_000_000)
        self.assertEqual(full[0]["start"], PILOT + 1)
        for manifest in runner.manifests:
            training = manifest["training"]
            self.assertEqual(training["cuda_devices"], DEVICES)
            self.assertEqual(training["batch_size"], 64)
            self.assertEqual(training["target_attempts"], 15_625)
            self.assertEqual(training["checkpoint_every_attempts"], 1024)
            self.assertIs(training["require_all_updates"], True)
            self.assertIs(manifest["objective"]["prevalidated_device_closure_audit"], True)
            self.assertEqual(manifest["objective"]["sampled_neighbor_count"], 4)
            self.assertEqual(manifest["model"]["structural_blocks"], 8)

    def test_stale_result_blocks_next_process(self):
        runner = NativeFixture(self.directory, self.checkpoint, self.dataset_sha, stale_report=True)
        with self.assertRaisesRegex(LaunchError, "native report"):
            train(runner, self.directory / "cnot103-train", self.base,
                  self.dataset_sha, self.checkpoint, "full", 0)
        self.assertEqual(len(runner.manifests), 1)

    def test_resume_refuses_changed_execution_contract(self):
        path = self.directory / "contract.json"
        with self.assertRaisesRegex(LaunchError, "lacks"):
            bind_contract(path, {"batch": 64}, True)
        bind_contract(path, {"batch": 64}, False)
        bind_contract(path, {"batch": 64}, True)
        with self.assertRaisesRegex(LaunchError, "changed"):
            bind_contract(path, {"batch": 32}, True)

    def test_vram_summary_maps_physical_uuid_and_preserves_missing_card(self):
        sample = self.directory / "vram.csv"
        sample.write_text("now, GPU-b, 120\nnow, GPU-a, 33\nagain, GPU-b, 100\n")
        devices = [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}, {"uuid": "GPU-c"}]
        self.assertEqual(sampled_vram(sample, devices), {
            "status": "incomplete", "peak_mib_by_cuda_ordinal": [33, 120, None],
        })
        self.assertEqual(sampled_vram(sample, devices[:2])["status"], "sampled")

    def test_timeout_terminates_subprocess(self):
        from run_a100_training import Runner

        runner = Runner(self.directory, 10, {})
        import subprocess
        with self.assertRaises(subprocess.TimeoutExpired):
            runner.run("fixture", [sys.executable, "-c", "import time; time.sleep(60)"], max_seconds=.3)
        self.assertTrue((self.directory / "fixture.stderr").is_file())


if __name__ == "__main__":
    unittest.main()
