#!/usr/bin/env bash
# Prepare the private handoff for one 8xA100 pilot before renting the node.
set -euo pipefail
umask 077

exec 3>&1
exec >/dev/null 2>&1
phase=preflight
trap 'status=$?; if (( status != 0 )); then printf "a100_stage=failed_%s\n" "$phase" >&3; fi' EXIT

mark() {
    phase=$1
    printf 'a100_stage=%s\n' "$phase" >&3
}

[[ $# == 1 && ${GITHUB_ACTIONS:-} == true && ${RUNNER_ENVIRONMENT:-} == github-hosted ]]
[[ ${RUNNER_OS:-} == Linux && ${RUNNER_ARCH:-} == X64 ]]
[[ ${GITHUB_SHA:-} =~ ^[0-9a-f]{40}$ ]]
[[ ${CNOT103_HOLDOUT_REVISION:-} =~ ^[0-9a-f]{40}$ ]]
[[ ${CNOT103_HOLDOUT_SHA256:-} =~ ^[0-9a-f]{64}$ ]]
runner_temp=$(realpath -e "${RUNNER_TEMP:?}")
stage=$(realpath -m "$1")
[[ $stage == "$runner_temp/"* ]]
mkdir -m 700 -- "$stage"
exec >"$stage/stage.log" 2>&1

source_root=$(git rev-parse --show-toplevel)
[[ $(git -C "$source_root" rev-parse HEAD) == "$GITHUB_SHA" ]]
[[ -z $(git -C "$source_root" status --porcelain) ]]
rust_toolchain=$(rustc --print sysroot)
[[ -x $rust_toolchain/bin/cargo && -x $rust_toolchain/bin/rustc ]]
docker info >/dev/null
available_kib=$(df -Pk "$stage" | awk 'NR == 2 { print $4 }')
[[ $available_kib =~ ^[0-9]+$ && $available_kib -ge 12582912 ]]

image='pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel@sha256:97ec2a667dd7560c615bf50a95b2fb85a673ae233a55da1706e8e04e6d6d518e'
bundle="$stage/bundle"
mkdir -m 700 -- "$bundle" "$bundle/bin" "$bundle/data" "$stage/home" "$stage/cargo-home"
install -m 600 -- "$source_root/.github/training-profiles/n10-test-support-v1.json" "$bundle/feature-profile.json"

mark dataset_candidate
scripts="$source_root/.github/scripts"
python3 "$scripts/fetch_public_holdout.py" \
    --experiment-root "$stage" \
    --expected-revision "$CNOT103_HOLDOUT_REVISION" \
    --expected-sha256 "$CNOT103_HOLDOUT_SHA256"
python3 "$scripts/rebuild_frozen_dataset.py" \
    --experiment-root "$stage" \
    --holdout-sqlite "$stage/input/full_shared_native_holdout_20261001.sqlite" \
    --output "$bundle/data/frozen.json" \
    --receipt "$bundle/data/build.receipt.json" \
    --builder-source-revision "$GITHUB_SHA" \
    --expected-holdout-revision "$CNOT103_HOLDOUT_REVISION" \
    --expected-holdout-sha256 "$CNOT103_HOLDOUT_SHA256" \
    --seed 202611190001
dataset_sha=$(<"$bundle/data/frozen.sha256")
[[ $dataset_sha =~ ^[0-9a-f]{64}$ ]]

mark image_pull
timeout --signal=TERM --kill-after=15s 25m docker pull "$image"

mark release_and_validation
timeout --signal=TERM --kill-after=15s 90m docker run --rm -i --pull=never \
    --platform linux/amd64 --user "$(id -u):$(id -g)" \
    --volume "$source_root:/source:ro" --volume "$stage:/work" \
    --volume "$rust_toolchain:/rust-toolchain:ro" --workdir /source/native \
    --env HOME=/work/home --env CARGO_HOME=/work/cargo-home \
    --env CARGO_TARGET_DIR=/work/cargo-target --env PYTHONDONTWRITEBYTECODE=1 \
    --env PATH=/rust-toolchain/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    --env CUDA_HOME=/usr/local/cuda --env CUDAToolkit_ROOT=/usr/local/cuda \
    --env CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda --env CUDACXX=/usr/local/cuda/bin/nvcc \
    --env PYTHON=/opt/conda/bin/python --env LIBTORCH_USE_PYTORCH=1 \
    --env CNOT103_CUDA_ARCHITECTURES=80 --env TORCH_CUDA_ARCH_LIST=8.0 \
    --entrypoint /bin/bash "$image" -seu -- "$dataset_sha" <<'BUILD'
set -o pipefail
umask 077
dataset_sha=$1
command -v nvcc cmake c++ cuobjdump

torch_lib=$(python - <<'PY'
from pathlib import Path
import torch

assert torch.__version__.split("+", 1)[0] == "2.9.0"
assert torch.version.cuda == "12.8"
assert "sm_80" in torch._C._cuda_getArchFlags().split()
torch_lib = Path(torch.__file__).resolve().parent / "lib"
assert all((torch_lib / library).is_file() for library in ("libtorch_cpu.so", "libtorch_cuda.so"))
print(torch_lib)
PY
)
[[ $(python3 -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")') == "$torch_lib" ]]
export LD_LIBRARY_PATH="$torch_lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

python /source/.github/scripts/build_training_manifest.py \
    --profile /work/bundle/feature-profile.json --dataset-path /work/bundle/data/frozen.json \
    --dataset-sha256 "$dataset_sha" --checkpoint-dir /work/validation-checkpoints \
    --attempts 157 --target-attempts 15625 --gpu-count 8 --batch-size 64 \
    --checkpoint-every-attempts 1024 --prevalidated-device-closure-audit \
    --require-all-updates --output /work/validation-manifest.json
cargo build --release --locked --no-default-features --bin cnot103-validate-data
/work/cargo-target/release/cnot103-validate-data /work/bundle/data/frozen.json "$dataset_sha"
python /source/.github/scripts/rebuild_frozen_dataset.py --finalize-dataset \
    --experiment-root /work --output /work/bundle/data/frozen.json \
    --receipt /work/bundle/data/build.receipt.json --expected-dataset-sha256 "$dataset_sha"
install -m 700 /work/cargo-target/release/cnot103-validate-data /work/bundle/bin/

cargo build --release --locked --features cuda --bin cnot103-train --bin cnot103-validate-manifest
for name in cnot103-train cnot103-validate-manifest; do
    executable="/work/cargo-target/release/$name"
    ldd "$executable" >"/work/$name.linkage"
    # The runner has the CUDA toolkit and Torch. The rental supplies the GPU driver.
    awk '/=> not found/ && $1 != "libcuda.so.1" { missing = 1 } END { exit missing }' "/work/$name.linkage"
    install -m 700 "$executable" /work/bundle/bin/
done
cuobjdump --list-elf /work/bundle/bin/cnot103-train >/work/cuda-architectures.log
grep -q 'sm_80' /work/cuda-architectures.log
/work/bundle/bin/cnot103-validate-manifest /work/validation-manifest.json >/work/native-manifest.log
grep -Fxq 'manifest_profile=valid' /work/native-manifest.log
grep -Fxq 'model_input_slots=102' /work/native-manifest.log
BUILD

mark bundle
profile_sha=$(sha256sum "$bundle/feature-profile.json" | cut -d ' ' -f 1)
(
    cd -- "$bundle"
    sha256sum bin/cnot103-train bin/cnot103-validate-manifest bin/cnot103-validate-data \
        data/frozen.json data/frozen.sha256 data/build.receipt.json feature-profile.json >SHA256SUMS
    sha256sum -c SHA256SUMS
    tar -cf "$stage/bundle.tar" SHA256SUMS bin data feature-profile.json
)
bundle_sha=$(sha256sum "$stage/bundle.tar" | cut -d ' ' -f 1)
printf '%s\n' "$bundle_sha" >"$stage/bundle.sha256"
python3 - "$stage/stage.json" "$GITHUB_SHA" "$dataset_sha" "$profile_sha" "$image" "$bundle_sha" <<'PY'
import json
from pathlib import Path
import sys

path, source, dataset, profile, image, bundle = sys.argv[1:]
Path(path).write_text(json.dumps({
    "schema": "cnot103_a100_stage_v1",
    "source_sha": source,
    "dataset_sha256": dataset,
    "profile_sha256": profile,
    "image": image,
    "install_torch_wheel": False,
    "bundle_sha256": bundle,
}, sort_keys=True) + "\n", encoding="utf-8")
PY
mark ready
