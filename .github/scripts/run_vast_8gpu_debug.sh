#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=/root/cnot8-debug
status=/workspace/cnot8-debug-status
mkdir -p "$root" "$status"
exec 9>"$root/lock"
flock -n 9 || exit 0
exec >>"$root/work.private.log" 2>&1
export PATH="/opt/conda/bin:/usr/local/cuda/bin:/root/.cargo/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0 DEBIAN_FRONTEND=noninteractive
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
deadline=$1
rev=$2
[[ "$deadline" =~ ^[0-9]{10}$ && "$rev" =~ ^[0-9a-f]{40}$ ]]
phase=bootstrap
mark() { phase=$1; touch "$status/$phase"; }
finish() {
    code=$?
    if ((code)); then touch "$status/failed_$phase"; fi
    touch "$status/finished"
    python3 - <<'STOP' || :
import os, re, json, urllib.request
i=os.environ.get("CONTAINER_ID","")
k=os.environ.get("CONTAINER_API_KEY","")
if re.fullmatch(r"[0-9]+",i) and k:
    req=urllib.request.Request(f"https://console.vast.ai/api/v0/instances/{i}/",data=json.dumps({"state":"stopped"}).encode(),method="PUT",headers={"Authorization":f"Bearer {k}","Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=7) as reply: json.load(reply)
    except OSError:
        pass
STOP
}
trap finish EXIT
limit() {
    local max=$1 remain
    shift
    remain=$((deadline-$(date +%s)-45))
    ((remain>0))
    if ((max>remain)); then max=$remain; fi
    timeout --signal=TERM --kill-after=10s "$max" "$@"
}
mark gpu_environment
torch_lib_and_arch=$(python3 - <<'TORCH'
import torch
from pathlib import Path
assert torch.__version__.split("+")[0] == "2.9.0" and torch.version.cuda == "12.8"
assert torch.cuda.device_count() == 8
caps = {torch.cuda.get_device_capability(i) for i in range(8)}
assert len(caps) == 1
major, minor = caps.pop()
print(f"{major}.{minor}")
print(Path(torch.__file__).resolve().parent / "lib")
TORCH
)
[[ "$torch_lib_and_arch" == *$'\n'* ]]
arch=${torch_lib_and_arch%%$'\n'*}
torch_lib=${torch_lib_and_arch#*$'\n'}
[[ "$arch" =~ ^[0-9]+\.[0-9]$ && -f "$torch_lib/libtorch_cuda.so" ]]
arch_number="${arch/.}"
touch "$status/gpu_count_8" "$status/sm_$arch_number"
toolkit=/usr/local/cuda
export LD_LIBRARY_PATH="$torch_lib:$toolkit/lib64:$LD_LIBRARY_PATH"
export CNOT103_CUDA_ARCHITECTURES="$arch_number" TORCH_CUDA_ARCH_LIST="$arch"

mark probe_source
probe=${CNOT8_DEBUG_PROBE_SOURCE:-}
if [[ -z "$probe" && -n "${BASH_SOURCE[0]:-}" ]]; then
    probe="$(dirname -- "${BASH_SOURCE[0]}")/cnot8_debug_probe.py"
fi
if [[ ! -f "$probe" ]]; then
    probe="$root/cnot8_debug_probe.py"
    limit 45 python3 - "$rev" "$probe" <<'PYTHON'
import pathlib
import sys
import urllib.request

revision, destination = sys.argv[1:]
url = (
    "https://raw.githubusercontent.com/TryDotAtwo/cnot-neural-synth-frontier6/"
    f"{revision}/.github/scripts/cnot8_debug_probe.py"
)
with urllib.request.urlopen(url, timeout=20) as response:
    source = response.read(64 * 1024 + 1)
if not 0 < len(source) <= 64 * 1024:
    raise ValueError("invalid diagnostic source size")
compile(source, destination, "exec")
pathlib.Path(destination).write_bytes(source)
PYTHON
fi
mark nccl
limit 380 python3 "$probe" "$root" "$status" >"$root/nccl.private.log" 2>&1

mark os_tools
need=0
for binary in git curl cmake c++ make; do command -v "$binary" >/dev/null || need=1; done
if ((need)); then
    limit 120 apt-get update -qq
    limit 180 apt-get install -y -qq git curl ca-certificates cmake build-essential
fi
mark cmake
if ! cmake --version | python3 -c 'import sys; raise SystemExit(tuple(map(int,sys.stdin.readline().split()[-1].split(".")[:2])) < (3,24))'; then
    limit 120 python3 -m pip install --disable-pip-version-check --no-cache-dir cmake==3.31.6
fi
mark rust_install
if ! command -v cargo >/dev/null; then
    limit 180 bash -o pipefail -c 'curl -fsSL --retry 2 https://sh.rustup.rs | sh -s -- -y --profile minimal' &
    rust_pid=$!
else
    rust_pid=
fi
mark checkout
repo="$root/source"
mkdir "$repo"
git -C "$repo" init -q
git -C "$repo" remote add origin https://github.com/TryDotAtwo/cnot-neural-synth-frontier6.git
limit 90 git -C "$repo" fetch -q --depth=1 --filter=blob:none origin "$rev"
git -C "$repo" sparse-checkout set --no-cone '/.github/' '/native/'
limit 140 git -C "$repo" checkout -q --detach FETCH_HEAD
[[ $(git -C "$repo" rev-parse HEAD) == "$rev" ]]
scripts="$repo/.github/scripts"
export LIBTORCH_USE_PYTORCH=1 PYTHON=/opt/conda/bin/python3 VIRTUAL_ENV=/opt/conda
export CUDA_HOME="$toolkit" CUDAToolkit_ROOT="$toolkit" CUDA_TOOLKIT_ROOT_DIR="$toolkit" CUDACXX="$toolkit/bin/nvcc"
export CARGO_TARGET_DIR="$root/cargo" CARGO_BUILD_JOBS=12
mark dataset
mkdir "$root/data"
GITHUB_ENV="$root/holdout.env" python3 "$scripts/fetch_public_holdout.py" --discover-current-pin
source "$root/holdout.env"
limit 150 python3 "$scripts/fetch_public_holdout.py" --experiment-root "$root" --expected-revision "$CNOT103_HOLDOUT_REVISION" --expected-sha256 "$CNOT103_HOLDOUT_SHA256"
limit 180 python3 "$scripts/rebuild_frozen_dataset.py" --experiment-root "$root" --holdout-sqlite "$root/input/full_shared_native_holdout_20261001.sqlite" \
    --output "$root/data/frozen.json" --receipt "$root/data/build.receipt.json" --builder-source-revision "$rev" \
    --expected-holdout-revision "$CNOT103_HOLDOUT_REVISION" --expected-holdout-sha256 "$CNOT103_HOLDOUT_SHA256" --seed 202611190001
sha=$(<"$root/data/frozen.sha256")
[[ "$sha" =~ ^[a-f0-9]{64}$ ]]
mark rust_install
[[ -z "$rust_pid" ]] || wait "$rust_pid"
mark build
limit 900 cargo build --release --locked --features cuda --manifest-path "$repo/native/Cargo.toml" --bin cnot103-train --bin cnot103-validate-manifest --bin cnot103-validate-data
mark seal
"$CARGO_TARGET_DIR/release/cnot103-validate-data" "$root/data/frozen.json" "$sha"
python3 "$scripts/rebuild_frozen_dataset.py" --finalize-dataset --experiment-root "$root" \
    --output "$root/data/frozen.json" --receipt "$root/data/build.receipt.json" --expected-dataset-sha256 "$sha"
mark choose_mode
mode=$(<"$root/mode")
[[ "$mode" == default || "$mode" == single || "$mode" == single_fenced ]]
if [[ "$mode" != default ]]; then
    export NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 NCCL_CUMEM_ENABLE=0
fi
if [[ "$mode" == single_fenced ]]; then
    export CNOT103_STAGE_PROFILE=1 CNOT103_STAGE_PROFILE_PROGRESS=1
fi
mark train
profile="$repo/.github/training-profiles/n10-test-support-v1.json"
for n in 1 2; do
    mark "train_$n"
    extra=()
    ((n==1)) || extra=(--resume)
    manifest="$root/train-$n.json"
    python3 "$scripts/build_training_manifest.py" --profile "$profile" --dataset-path "$root/data/frozen.json" \
        --dataset-sha256 "$sha" --checkpoint-dir "$root/checkpoints" --attempts 1 --target-attempts 2 \
        --gpu-count 8 --batch-size 64 --checkpoint-every-attempts 1 --prevalidated-device-closure-audit \
        --require-all-updates --output "$manifest" "${extra[@]}"
    "$CARGO_TARGET_DIR/release/cnot103-validate-manifest" "$manifest" >"$root/manifest-$n.private.log"
    start=$(date +%s%3N)
    if ! limit 900 "$CARGO_TARGET_DIR/release/cnot103-train" "$manifest" >"$root/train-$n.private.json" 2>"$root/train-$n.private.log"; then
        failure="$root/train-$n.private.log"
        grep -Eiq 'out of memory|CUBLAS_STATUS_ALLOC_FAILED' "$failure" && touch "$status/train_error_vram"
        grep -Eiq 'NCCL|unhandled cuda' "$failure" && touch "$status/train_error_collective"
        grep -Eiq 'illegal memory access|device-side assert|unspecified launch failure' "$failure" && touch "$status/train_error_cuda_execution"
        grep -Eiq 'checkpoint|resume' "$failure" && touch "$status/train_error_checkpoint"
        exit 1
    fi
    phase="report_$n"
    python3 "$scripts/cnot8_debug_probe.py" --report "$root" "$status" "$manifest" "$sha" "$n" "$(( $(date +%s%3N) - start ))"
done
mark done
