# Full CNOT training on eight A100s

This preset runs one process on a provisioned Linux node with eight complete
NVIDIA A100 cards (40 or 80 GB). CUDA ordinals 0–7 participate in the same
synchronous NCCL update. Batch 64 means eight examples per card, one reduction
of the full FP32 gradients, and one AdamW update on the master. The model has
eight structural blocks, 136,421,807 trainable parameters and 102 v25 inputs.
The sampled Bellman backup evaluates K=4 (two Qhat proposals and two seeded
exploration actions) and backpropagates through the root and the winning child.
The sampler crosses epoch boundaries without padding or dropping examples.
15,625 accepted updates consume exactly 1,000,000 examples over 100 epochs.

## Run from the approved remote environment

Use Python 3.11 or newer and the pinned source checkout and the sealed 10,000-train-row artifact with
all 14 widths from n=8 through n=144. Pass the previously recorded hashes of
the dataset and the explicitly selected feature context profile. The repository's
`n10-test-support-v1` profile has width-specific contexts at n=10. Use its
coverage interpretation when reporting results. A computed zero and unavailable
inputs have distinct model representations.

The tested build lane uses Rust, CMake, PyTorch 2.9.0 with CUDA 12.8 and CUDA devel
headers. Match that environment on the node and expose all eight A100s to the
process on an exclusive allocation. The launcher prevents another invocation
by the same Unix user in the same host namespace. Set `CUDAToolkit_ROOT` if nvcc is outside the normal toolkit layout.
A compatible persistent cargo target is optional. Reserve at least 57 GiB
free for the full run after compilation and keep the run directory on private
persistent storage outside the checkout. Use that same directory for resume.

The command is the payload for approved remote execution on an existing node.
It does not acquire a node or change provider state. The provider allocation
and spending limit remain outside the payload.

~~~sh
python3 .github/scripts/run_a100_training.py pilot \
  --source-sha "$SOURCE_SHA" \
  --dataset "$SEALED_DATASET" --dataset-sha256 "$DATASET_SHA256" \
  --profile "$FEATURE_PROFILE" --profile-sha256 "$PROFILE_SHA256" \
  --run-dir "$PRIVATE_RUN_DIR" --cargo-target-dir "$PRIVATE_SM80_CARGO_TARGET" \
  --time-limit-seconds "$PILOT_SECONDS"
~~~

Pilot performs 157 updates covering the first complete epoch plus 48 examples.
A second process restores the checkpoint and performs update 158. This is
saved training work. To continue, use the same command with mode `full` and
the separately authorized time limit. Full mode resumes at the latest complete
checkpoint, commits every 1,024 updates within its main segment and saves the
final checkpoint. A failed interval leaves the last committed checkpoint
available for resume. The wall deadline covers compile, validation, NCCL,
training and checkpoint operations with a short termination grace period.

Each invocation has its own private logs and `result.json`. The launcher checks
the ordered GPU selection, manifest and source identity, input hashes and
checkpoint progress. The native loader checks certificates, and the exact
one-step closure audit checks every legal child against held-out states before
training. Checkpoints store compact audit counters and reject a different
training contract on resume. Timing separates update intervals from
checkpoint writes and the remaining setup/finalization. The per-device
`nvidia-smi` CSV is sampled once per second during a training process and gives
an observed high-water mark mapped by GPU UUID to CUDA ordinal. The receipt
marks incomplete sampling explicitly. It may miss shorter allocation spikes.

Keep the pilot's measured rows/s, checkpoint and restore times, topology, and
sampled peak memory private. The forecast projects the observed average on
the first epoch; separately account for hardware provisioning and locked
search evaluation. At a 10-hour budget the maximum average end-to-end interval
is 2.304 seconds per accepted update, before allowing for those expenses.
Run paired replay-verified search with the selected dataset and checkpoints
as a separate quality measurement. A completed schedule alone establishes
training work and checkpoint integrity.
