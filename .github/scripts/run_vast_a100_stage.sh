#!/usr/bin/env bash
# Run the verified staged CNOT payload on the one instance supplied by the controller.
set -euo pipefail
umask 077

stage="${CNOT_A100_STAGE_DIR:?}"
source_sha="${CNOT_PILOT_SOURCE_SHA:?}"
deadline="${CNOT_PILOT_WORK_DEADLINE_EPOCH:?}"
destination="root@${CNOT_VAST_SSH_HOST:?}"
[[ "$source_sha" =~ ^[a-f0-9]{40}$ && "$deadline" =~ ^[0-9]+$ ]]
[[ "$destination" =~ ^root@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]]
bundle_sha="$(tr -d '\r\n' <"$stage/bundle.sha256")"
dataset_sha="$(jq -er '.dataset_sha256' "$stage/stage.json")"
profile_sha="$(jq -er '.profile_sha256' "$stage/stage.json")"
[[ "$(jq -er '.source_sha' "$stage/stage.json")" == "$source_sha" ]]
for digest in "$bundle_sha" "$dataset_sha" "$profile_sha"; do
    [[ "$digest" =~ ^[a-f0-9]{64}$ ]]
done
printf '%s  %s\n' "$bundle_sha" "$stage/bundle.tar" | sha256sum --check --status

ssh_cmd=(ssh -T -p "${CNOT_VAST_SSH_PORT:?}" -i "${CNOT_VAST_SSH_KEY:?}"
    -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$stage/known_hosts"
    -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$destination")
log="$stage/remote.private.log"
root=/root/cnot103-a100-pilot
ssh_ready=no
for _ in {1..12}; do
    if "${ssh_cmd[@]}" true >>"$log" 2>&1; then
        ssh_ready=yes
        break
    fi
    if (( $(date +%s) + 300 >= deadline )); then
        break
    fi
    sleep 5
done
if [[ "$ssh_ready" != yes ]]; then
    echo 'pilot_signal=ssh_unavailable'
    exit 1
fi
echo 'pilot_signal=ssh_ready'
if ! "${ssh_cmd[@]}" "umask 077; mkdir '$root' && cat >'$root/bundle.tar'" \
    <"$stage/bundle.tar" >>"$log" 2>&1; then
    echo 'pilot_signal=stage_transfer_failed'
    exit 1
fi
echo 'pilot_signal=stage_transferred'

status=0
"${ssh_cmd[@]}" bash -s -- "$source_sha" "$bundle_sha" "$dataset_sha" "$profile_sha" "$deadline" \
    >"$stage/pilot-signal.private.log" 2>>"$log" <<'REMOTE' || status=$?
set -euo pipefail
umask 077
export PATH="/opt/conda/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
source_sha="$1"
bundle_sha="$2"
dataset_sha="$3"
profile_sha="$4"
deadline="$5"
root=/root/cnot103-a100-pilot
cd "$root"
printf '%s  %s\n' "$bundle_sha" bundle.tar | sha256sum --check --status
mkdir bundle source
tar -xf bundle.tar -C bundle
(cd bundle && sha256sum --check --status SHA256SUMS)
mapfile -t cards < <(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ "${#cards[@]}" -eq 8 ]]
for card in "${cards[@]}"; do
    [[ "$card" =~ A100[-[:space:]]SXM4 ]] || exit 12
done
git -C source init --quiet
git -C source remote add origin https://github.com/TryDotAtwo/cnot-neural-synth-frontier6.git
git -C source fetch --quiet --depth=1 --filter=blob:none origin "$source_sha"
git -C source sparse-checkout set --no-cone '/.github/scripts/'
git -C source checkout --quiet --detach FETCH_HEAD
seconds=$((deadline - $(date +%s) - 15))
(( seconds > 120 ))
echo 'pilot_signal=training_entered'
python3 source/.github/scripts/run_a100_training.py pilot \
    --source-sha "$source_sha" \
    --dataset "$root/bundle/data/frozen.json" --dataset-sha256 "$dataset_sha" \
    --profile "$root/bundle/feature-profile.json" --profile-sha256 "$profile_sha" \
    --prebuilt-bin-dir "$root/bundle/bin" --run-dir "$root/run" --time-limit-seconds "$seconds" \
    >"$root/launcher.private.log" 2>&1
python3 - "$root/run" <<'PYTHON'
import json
import pathlib
import sys

directory = pathlib.Path(sys.argv[1]) / "invocations"
result_path, = directory.glob("*/result.json")
result = json.loads(result_path.read_text())
pilot = result["intervals"][0]
seconds = pilot["update_seconds"] / (pilot["end"] - pilot["start"])
if seconds <= 1:
    update = "at_most_one_second"
elif seconds <= 2:
    update = "one_to_two_seconds"
elif seconds <= 4:
    update = "two_to_four_seconds"
else:
    update = "above_four_seconds"
print("pilot_update_band=" + update)
print("pilot_training_projection_10h=" + (
    "within" if result["projected_training_seconds"] <= 36000 else "above"
))
values = [
    peak
    for interval in result["intervals"]
    for peak in interval["vram"]["peak_mib_by_cuda_ordinal"]
]
if len(values) != 16 or any(peak is None for peak in values):
    memory = "unavailable"
elif max(values) < 16 * 1024:
    memory = "under_16_gib"
elif max(values) < 24 * 1024:
    memory = "under_24_gib"
elif max(values) < 32 * 1024:
    memory = "under_32_gib"
else:
    memory = "at_least_32_gib"
print("pilot_peak_vram_band=" + memory)
print("pilot_signal=epoch_and_resume_complete")
PYTHON
REMOTE

grep -Ex \
    'pilot_signal=(training_entered|epoch_and_resume_complete)|pilot_update_band=(at_most_one_second|one_to_two_seconds|two_to_four_seconds|above_four_seconds)|pilot_training_projection_10h=(within|above)|pilot_peak_vram_band=(under_16_gib|under_24_gib|under_32_gib|at_least_32_gib|unavailable)' \
    "$stage/pilot-signal.private.log" || :
if (( status != 0 )); then
    echo 'pilot_signal=remote_pilot_failed'
fi
exit "$status"
