#!/usr/bin/env bash
# Transfer and invoke the prebuilt 2xRTX3060 payload on the controller's node.
set -euo pipefail
umask 077
exec 3>&1
exec 2>/dev/null

signal() { printf 'pilot_signal=%s\n' "$1" >&3; }

phase=inputs
trap 'status=$?; if (( status != 0 )) && [[ $phase == inputs ]]; then signal failed_inputs; fi' EXIT
stage=${CNOT_PILOT_STAGE_DIR:-${CNOT_A100_STAGE_DIR:?}}
source_sha=${CNOT_PILOT_SOURCE_SHA:?}
deadline=${CNOT_PILOT_WORK_DEADLINE_EPOCH:?}
destination="root@${CNOT_VAST_SSH_HOST:?}"
port=${CNOT_VAST_SSH_PORT:?}
key=${CNOT_VAST_SSH_KEY:?}
[[ $source_sha =~ ^[0-9a-f]{40}$ && $deadline =~ ^[1-9][0-9]{9}$ ]]
[[ $destination =~ ^root@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 && -r $key ]]
[[ -f $stage/stage.json && -f $stage/bundle.tar && -f $stage/bundle.sha256 ]]
exec 2>>"$stage/remote.private.log"

bundle_sha=$(<"$stage/bundle.sha256")
[[ $bundle_sha =~ ^[0-9a-f]{64}$ ]]
jq -e --arg source "$source_sha" --arg bundle "$bundle_sha" '
    .schema == "cnot103_a100_stage_v1" and .target == "rtx3060" and
    .cuda_arch == "sm_86" and .gpu_count == 2 and .batch_size == 4 and
    .install_torch_wheel == false and .source_sha == $source and
    .bundle_sha256 == $bundle
' "$stage/stage.json" >/dev/null
dataset_sha=$(jq -er '.dataset_sha256' "$stage/stage.json")
profile_sha=$(jq -er '.profile_sha256' "$stage/stage.json")
[[ $dataset_sha =~ ^[0-9a-f]{64}$ && $profile_sha =~ ^[0-9a-f]{64}$ ]]
printf '%s  %s\n' "$bundle_sha" "$stage/bundle.tar" | sha256sum --check --status
stage_sha=$(sha256sum "$stage/stage.json" | cut -d ' ' -f 1)

ssh_cmd=(ssh -T -p "$port" -i "$key"
    -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$stage/known_hosts"
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$destination")

bounded_ssh() {
    local max_seconds=$1 remaining
    shift
    # Leave time for the wrapper to report the outcome before the caller's cutoff.
    remaining=$((deadline - $(date +%s) - 10))
    (( remaining > 0 )) || return 124
    if (( max_seconds > 0 && remaining > max_seconds )); then remaining=$max_seconds; fi
    timeout --signal=TERM --kill-after=5s "${remaining}s" "${ssh_cmd[@]}" "$@"
}

phase=transport
ssh_ready=no
for _ in {1..12}; do
    if (( $(date +%s) + 120 >= deadline )); then break; fi
    if bounded_ssh 15 true </dev/null >/dev/null; then
        ssh_ready=yes
        break
    fi
    sleep 5
done
if [[ $ssh_ready != yes ]]; then
    signal ssh_unavailable
    exit 1
fi
signal ssh_ready

root=/root/cnot103-rtx3060-pilot
if ! tar -cf - -C "$stage" bundle.tar stage.json \
    | bounded_ssh 0 "umask 077; mkdir '$root' && tar -xf - -C '$root' bundle.tar stage.json" >/dev/null; then
    signal stage_transfer_failed
    exit 1
fi
signal stage_transferred

signals='pilot_signal=(training_entered|inputs_verified|cuda_verified|batch4_update|batch4_resume|batch16_measured|search_replay_complete|failed_inputs|failed_cuda|failed_train|failed_resume|failed_batch16|failed_search|partial_deadline)'
timing='pilot_timing=batch(4|16)_(le_1s|le_2s|le_5s|le_10s|le_30s|gt_30s)'
peak='pilot_peak=batch(4|16)_gpu(0|1)_(le_4gib|le_8gib|le_10gib|le_11gib|over_11gib|unavailable)'
allowed="$signals|$timing|$peak"

status=0
bounded_ssh 0 \
    "bash -s -- '$root' '$deadline' '$source_sha' '$bundle_sha' '$stage_sha' '$dataset_sha' '$profile_sha' '$allowed'" \
    >"$stage/pilot-signal.private.log" <<'REMOTE' || status=$?
set -euo pipefail
umask 077
export PATH="/opt/conda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=$1
deadline=$2
source_sha=$3
bundle_sha=$4
stage_sha=$5
dataset_sha=$6
profile_sha=$7
allowed=$8
cd -- "$root"
exec 2>>"$root/preflight.private.log"
phase=inputs
trap 'status=$?; if (( status != 0 )); then
    case "$phase" in
        inputs) printf "pilot_signal=failed_inputs\n" ;;
        cuda) printf "pilot_signal=failed_cuda\n" ;;
    esac
fi' EXIT

printf '%s  stage.json\n%s  bundle.tar\n' "$stage_sha" "$bundle_sha" | sha256sum --check --status
mkdir -m 700 bundle
tar -xf bundle.tar -C bundle
(cd bundle && sha256sum --check --status SHA256SUMS)
grep -Fxq "$dataset_sha  data/frozen.json" bundle/SHA256SUMS
grep -Fxq "$profile_sha  feature-profile.json" bundle/SHA256SUMS
[[ -f bundle/scripts/run_3060_smoke.py ]]

phase=cuda
nvidia-smi topo -m >>"$root/preflight.private.log"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >>"$root/preflight.private.log"
df -Pk "$root" >>"$root/preflight.private.log"
torch_lib=$(python3 - <<'PY'
from pathlib import Path
import re
import torch

if (torch.__version__.split("+", 1)[0] != "2.9.0" or torch.version.cuda != "12.8"
        or torch.cuda.device_count() != 2 or "sm_86" not in torch.cuda.get_arch_list()):
    raise RuntimeError("PyTorch CUDA device contract differs")
for index in range(2):
    props = torch.cuda.get_device_properties(index)
    if (not re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX 3060", props.name, re.IGNORECASE)
            or (props.major, props.minor) != (8, 6) or props.total_memory < 11 * (1 << 30)):
        raise RuntimeError("expected two full 12 GiB RTX 3060 GPUs")
    if torch.ones(1, device=f"cuda:{index}").item() != 1:
        raise RuntimeError("CUDA device probe failed")
print(Path(torch.__file__).resolve().parent / "lib")
PY
)
cuda_lib="${CUDA_HOME:-/usr/local/cuda}/lib64"
export LD_LIBRARY_PATH="$torch_lib:$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for name in cnot103-train cnot103-validate-manifest cnot103-validate-data cnot103-search cnot103-hamming-search; do
    executable="bundle/bin/$name"
    [[ -f $executable && -x $executable ]]
    ldd "$executable" >"$root/$name.linkage.private.log"
    if grep -q '=> not found' "$root/$name.linkage.private.log"; then exit 1; fi
done

phase=payload
if (( $(date +%s) + 10 >= deadline )); then
    echo 'pilot_signal=partial_deadline'
    exit 15
fi
echo 'pilot_signal=training_entered'
set +e
python3 -u bundle/scripts/run_3060_smoke.py "$root" "$deadline" "$source_sha" \
    2>"$root/smoke.stderr.private.log" | tee "$root/smoke.stdout.private.log" | grep --line-buffered -Ex "$allowed"
codes=("${PIPESTATUS[@]}")
set -e
if (( codes[0] != 0 )); then exit "${codes[0]}"; fi
if (( codes[1] != 0 || codes[2] != 0 )); then exit 1; fi
REMOTE

grep -Ex "$allowed" "$stage/pilot-signal.private.log" >&3 || :
if (( status == 124 || status == 137 )); then
    signal partial_deadline
elif (( status != 0 )); then
    signal remote_pilot_failed
fi
exit "$status"
