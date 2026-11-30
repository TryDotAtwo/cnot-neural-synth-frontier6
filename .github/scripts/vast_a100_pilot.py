#!/usr/bin/env python3
"""GitHub-hosted controller for one bounded, on-demand 8×A100 SXM4 pilot."""

from __future__ import annotations

import hashlib
import hmac
import os
import pathlib
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import vast_probe_existing_2x3060 as probe
import vast_rent_rebuild_dataset as base


REPOSITORY = "TryDotAtwo/cnot-neural-synth-frontier6"
IMAGE = (
    "pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel@"
    "sha256:97ec2a667dd7560c615bf50a95b2fb85a673ae233a55da1706e8e04e6d6d518e"
)
HOUR_SECONDS = 3600
STOP_RESERVE_SECONDS = 8 * 60
START_LIMIT_SECONDS = 15 * 60
UNCERTAIN_CREATE_SECONDS = 2 * 60
POLL_SECONDS = 5
API_TIMEOUT_SECONDS = 25  # probe.api_json's per-request timeout
IMAGE_DOWNLOAD_RESERVE_GB = 16.0
TRANSFER_UPLOAD_GB = 1.0
LABEL_PREFIX = "cnot103-a100-"
RTX3060_LABEL_PREFIX = "cnot103-rtx3060-"
RTX3060_ACTIVE_RATE_CAP = 0.35
STOPPED = {"stopped", "exited"}
CALLBACK_STATUS = {
    b"pilot_signal": {
        b"ssh_unavailable", b"ssh_ready", b"stage_transfer_failed", b"stage_transferred",
        b"training_entered", b"remote_pilot_failed", b"epoch_and_resume_complete",
        b"inputs_verified", b"cuda_verified", b"batch4_update", b"batch4_resume",
        b"batch16_measured", b"search_replay_complete", b"failed_inputs", b"failed_cuda",
        b"failed_train", b"failed_resume", b"failed_search", b"partial_deadline",
        b"failed_batch16", b"batch16_incomplete", b"batch16_oom", b"checkpoint_parity_verified",
    },
    b"pilot_timing": {
        f"batch{batch}_{band}".encode("ascii")
        for batch in (4, 16)
        for band in ("le_1s", "le_2s", "le_5s", "le_10s", "le_30s", "gt_30s")
    },
    b"pilot_peak": {
        f"batch{batch}_gpu{gpu}_{band}".encode("ascii")
        for batch in (4, 16)
        for gpu in (0, 1)
        for band in ("le_4gib", "le_8gib", "le_10gib", "le_11gib", "over_11gib", "unavailable")
    },
    b"pilot_update_band": {
        b"at_most_one_second", b"one_to_two_seconds", b"two_to_four_seconds", b"above_four_seconds",
        b"four_to_eight_seconds", b"eight_to_sixteen_seconds", b"above_sixteen_seconds",
    },
    b"pilot_training_projection_10h": {b"within", b"above"},
    b"pilot_peak_vram_band": {
        b"under_16_gib", b"under_24_gib", b"under_32_gib", b"at_least_32_gib", b"unavailable",
        b"under_8_gib", b"eight_to_ten_gib", b"ten_to_eleven_gib", b"eleven_to_twelve_gib", b"at_least_12_gib",
    },
}


class PilotError(RuntimeError):
    pass


@dataclass(frozen=True)
class Claim:
    key: str
    source: str
    identity: str

    @property
    def prefix(self) -> str:
        family = RTX3060_LABEL_PREFIX if is_3060_pilot() else LABEL_PREFIX
        return f"{family}{hashlib.sha256(self.identity.encode()).hexdigest()[:12]}-"

    def label(self, epoch: int) -> str:
        message = f"{self.identity}:{epoch}".encode()
        tag = hmac.new(self.key.encode(), message, hashlib.sha256).hexdigest()[:24]
        return f"{self.prefix}{epoch}-{tag}"

    def signed_deadline(self, label: object) -> int | None:
        if not isinstance(label, str) or not label.startswith(self.prefix):
            return None
        match = re.fullmatch(r"([0-9]{10})-[0-9a-f]{24}", label[len(self.prefix):])
        if match is None:
            return None
        epoch = int(match[1])
        return epoch if hmac.compare_digest(label, self.label(epoch)) else None


@dataclass(frozen=True)
class Quote:
    ask_id: int
    machine_id: int
    active_hourly: float
    storage_hourly: float
    transfer_reserve: float
    transfer_download_gb: float

    @property
    def reserve(self) -> float:
        return self.storage_hourly * base.STOPPED_STORAGE_HOURS + self.transfer_reserve

    @property
    def projected_total(self) -> float:
        return self.active_hourly + self.reserve


def is_3060_pilot() -> bool:
    target = os.environ.get("CNOT_PILOT_TARGET", "a100")
    if target not in {"a100", "rtx3060"}:
        raise PilotError("unsupported_target")
    return target == "rtx3060"


def matches_hardware(row: dict) -> bool:
    return base.is_2x3060(row) if is_3060_pilot() else base.is_8xa100_sxm4(row)


def prior_spend_upper() -> float:
    # Already-posted A100 and debug-node charges were below $1.50. A $2
    # reserve also covers delayed billing after those three disks were deleted.
    return 2.0 if is_3060_pilot() else 0.0


def report(key: str, value: str) -> None:
    family = "rtx3060" if is_3060_pilot() else "a100"
    print(f"{family}_pilot_{key}={value}", flush=True)


def claim() -> Claim:
    if (
        os.environ.get("GITHUB_ACTIONS") != "true"
        or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY
    ):
        raise PilotError("unsupported_context")
    source, run_id, _ = base.run_identity()
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    if attempt != "1":
        raise PilotError("unsupported_run_attempt")
    key = base.api_key()
    identity = f"{REPOSITORY}:{source}:{run_id}:{attempt}"
    return Claim(key, source, identity)


def claim_is_ready() -> bool:
    return os.environ.get("CNOT_A100_CREATE_CLAIM_READY") == "yes"


def claimed_target(owned: Claim, expected_id: int | None = None) -> dict | None:
    matches = [row for row in base.instance_rows() if owned.signed_deadline(row.get("label")) is not None]
    if len(matches) > 1:
        raise PilotError("claim_identity_mismatch")
    row = matches[0] if matches else None
    if row is not None:
        ident = base.instance_id(row)
        if (
            ident is None or ident in probe.OWNED_INSTANCE_IDS
            or (expected_id is not None and ident != expected_id)
        ):
            raise PilotError("claim_identity_mismatch")
    return row


def fresh_claim(owned: Claim) -> None:
    rows = base.instance_rows()
    for row in rows:
        label = row.get("label")
        if owned.signed_deadline(label) is not None or (
            isinstance(label, str) and label.startswith((LABEL_PREFIX, RTX3060_LABEL_PREFIX))
            and probe.observed_state(row) not in STOPPED
        ):
            raise PilotError("claim_conflict")


def prepare(owned: Claim) -> int:
    fresh_claim(owned)
    output = os.environ.get("GITHUB_OUTPUT")
    if not output:
        raise PilotError("claim_output_missing")
    with pathlib.Path(output).open("a", encoding="utf-8") as stream:
        print("create_claim_ready=yes", file=stream)
    report("claim", "ready")
    return 0


def quote_from(row: dict, download_gb: float) -> Quote | None:
    if row.get("is_bid") not in (False, 0):
        return None
    ask_id = base.instance_id({"id": row.get("id")})
    machine_id = base.instance_id({"id": row.get("machine_id")})
    active = base.finite_number(row.get("dph_total"))
    storage = base.offer_storage_after_stop_reserve(
        row.get("storage_cost"), row.get("_quote_allocated_storage_gb")
    )
    download = base.finite_number(row.get("inet_down_cost"))
    upload = base.finite_number(row.get("inet_up_cost"))
    if (
        not ask_id or not machine_id or active is None or active <= 0 or storage is None
        or download is None or download < 0 or upload is None or upload < 0
    ):
        return None
    transfer = max(base.TRANSFER_RESERVE, download * download_gb + upload * TRANSFER_UPLOAD_GB)
    return Quote(ask_id, machine_id, active, storage / base.STOPPED_STORAGE_HOURS, transfer, download_gb)


def quote_is_within_cap(quote: Quote) -> bool:
    return (
        (not is_3060_pilot() or quote.active_hourly <= RTX3060_ACTIVE_RATE_CAP)
        and base.budget_allows(prior_spend_upper(), quote.active_hourly, run_hours=1.0, reserve=quote.reserve)
    )


def select_fresh_offer(download_gb: float) -> Quote:
    # Use one fresh, storage-priced market snapshot as the source of the contractual ask.
    # A separate ID-filtered market search can suppress bundled asks that are still rentable.
    if is_3060_pilot():
        empty, rows = base.offer_quote(pilot_3060=True)
    else:
        empty, rows = base.offer_quote(a100_pilot=True)
    if empty:
        raise PilotError("market_empty")
    candidates = [quote for row in rows if (quote := quote_from(row, download_gb)) is not None]
    if not candidates:
        raise PilotError("offer_ineligible")
    if is_3060_pilot():
        candidates = [quote for quote in candidates if quote_is_within_cap(quote)]
        if not candidates:
            raise PilotError("budget_gate")
    candidate = min(candidates, key=lambda quote: (quote.projected_total, quote.active_hourly, quote.ask_id))
    if not quote_is_within_cap(candidate):
        raise PilotError("budget_gate")
    return candidate


def create(owned: Claim, quote: Quote, epoch: int) -> int | None:
    try:
        response = probe.api_json(owned.key, f"/asks/{quote.ask_id}", "PUT", {
            "image": IMAGE,
            "disk": base.DISK_GB,
            "runtype": "ssh_proxy",
            "target_state": "running",
            "label": owned.label(epoch),
            "cancel_unavail": True,
        })
    except probe.ApiFailure:
        # A failed response may follow an accepted create. Never issue a second request.
        return None
    if isinstance(response, dict) and response.get("success") is False:
        report("create", "provider_rejected")
        return None
    return base.created_id(response)


def sleep_until_next_poll(deadline: float) -> None:
    remaining = deadline - time.monotonic() - API_TIMEOUT_SECONDS
    if remaining > 0:
        time.sleep(min(POLL_SECONDS, remaining))


def wait_running(owned: Claim, quote: Quote, expected_id: int | None, deadline: float) -> dict:
    while time.monotonic() + API_TIMEOUT_SECONDS < deadline:
        try:
            row = claimed_target(owned, expected_id)
        except probe.ApiFailure:
            row = None
        if row is not None:
            observed_id = base.instance_id(row)
            if expected_id is None:
                expected_id = observed_id
            status = probe.observed_state(row)
            if status in STOPPED | {"offline", "error"}:
                raise PilotError("target_start_failed")
            if status == "running":
                if time.monotonic() >= deadline:
                    break
                if not matches_hardware(row) or base.instance_id({"id": row.get("machine_id")}) != quote.machine_id:
                    raise PilotError("target_hardware_mismatch")
                try:
                    base.endpoint(row)
                except base.GateError:
                    sleep_until_next_poll(deadline)
                    continue
                return row
        sleep_until_next_poll(deadline)
    raise PilotError("target_start_unverified")


def exact_contract(owned: Claim, ident: int, label: object) -> dict:
    payload = probe.api_json(owned.key, f"/instances/{ident}")
    row = payload.get("instances") if isinstance(payload, dict) else None
    if not isinstance(row, dict):
        raise PilotError("contract_unverified")
    if base.instance_id(row) != ident or row.get("label") != label or owned.signed_deadline(label) is None:
        raise PilotError("claim_identity_mismatch")
    return row


def running_rates(row: dict, quote: Quote) -> tuple[float, float]:
    scope = row.get("instance")
    hourly = base.finite_number(scope.get("totalHour")) if isinstance(scope, dict) else None
    if hourly is None:
        hourly = base.finite_number(row.get("dph_total"))
    storage = base.finite_number(scope.get("diskHour")) if isinstance(scope, dict) else None
    if storage is None:
        storage = base.finite_number(row.get("storage_total_cost"))
    disk = base.finite_number(row.get("disk_space"))
    if hourly is None or hourly <= 0 or storage is None or storage < 0 or disk != base.DISK_GB:
        raise PilotError("instance_price_unverified")
    active_upper = max(hourly, quote.active_hourly)
    storage_upper = max(storage, quote.storage_hourly)
    reserve = storage_upper * base.STOPPED_STORAGE_HOURS + quote.transfer_reserve
    if (
        (is_3060_pilot() and active_upper > RTX3060_ACTIVE_RATE_CAP)
        or not base.budget_allows(prior_spend_upper(), active_upper, run_hours=1.0, reserve=reserve)
    ):
        raise PilotError("instance_budget_gate")
    return hourly, storage


def stop_claim(
    owned: Claim, deadline: float, expected_id: int | None = None,
) -> str:
    """Resolve late creates and verify actual state, retaining the new pilot disk."""
    absence_deadline = min(deadline, time.monotonic() + UNCERTAIN_CREATE_SECONDS)
    requested_at = float("-inf")
    while time.monotonic() + API_TIMEOUT_SECONDS < deadline:
        try:
            row = claimed_target(owned, expected_id)
            if row is None:
                if expected_id is None and time.monotonic() >= absence_deadline:
                    return "no_contract_observed"
            else:
                ident = base.instance_id(row)
                if ident is None:
                    return "ownership_unverified"
                expected_id = ident
                now = time.monotonic()
                observed = probe.observed_state(row)
                if observed in STOPPED and probe.requested_state(row) != "running":
                    if now + API_TIMEOUT_SECONDS >= deadline:
                        break
                    exact = exact_contract(owned, ident, row.get("label"))
                    if probe.observed_state(exact) in STOPPED and probe.requested_state(exact) != "running":
                        epoch = owned.signed_deadline(exact.get("label"))
                        return "verified" if epoch is not None and time.time() <= epoch else "verified_after_deadline"
                    now = time.monotonic()
                if now - requested_at >= 30 and now + 2 * API_TIMEOUT_SECONDS < deadline:
                    requested_at = now
                    base.api_instance_id(ident, "stopped")
        except PilotError:
            return "ownership_unverified"
        except (probe.ApiFailure, base.GateError):
            pass
        sleep_until_next_poll(deadline)
    return "stop_unverified"


def run_callback(argv: list[str], env: dict[str, str], timeout: float) -> str:
    with tempfile.TemporaryFile() as statuses:
        child = subprocess.Popen(
            argv, env=env, stdin=subprocess.DEVNULL, stdout=statuses,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return "deadline"
        finally:
            # An SSH/copy child can outlive the callback, so terminate its entire process group.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            statuses.seek(0)
            for line in statuses.read(8192).split(b"\n")[:-1]:
                key, _, value = line.partition(b"=")
                if key in CALLBACK_STATUS and value in CALLBACK_STATUS[key]:
                    print(line.decode("ascii"), flush=True)
    return {0: "passed", 10: "transport_failed", 11: "hardware_failed", 12: "training_failed",
            13: "resume_failed", 14: "inputs_failed", 15: "deadline"}.get(code, "failed")


def ssh_key(directory: pathlib.Path) -> tuple[pathlib.Path, str]:
    key = directory / "pilot_ed25519"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=10, check=True,
    )
    return key, key.with_suffix(".pub").read_text(encoding="ascii").strip()


def run(owned: Claim, argv: list[str]) -> int:
    if not claim_is_ready() or not argv:
        raise PilotError("claim_or_callback_missing")
    stage = os.environ.get("CNOT_A100_STAGE_DIR", "")
    if not stage:
        raise PilotError("inputs_failed")
    bundle = pathlib.Path(stage) / "bundle.tar"
    if not bundle.is_file():
        raise PilotError("inputs_failed")
    download_gb = IMAGE_DOWNLOAD_RESERVE_GB + bundle.stat().st_size / 1_000_000_000
    with tempfile.TemporaryDirectory(prefix="cnot-a100-ssh-") as scratch:
        key, public_key = ssh_key(pathlib.Path(scratch))
        fresh_claim(owned)
        quote = select_fresh_offer(download_gb)
        report("budget", "quoted_within_cap")
        return provision_and_run(owned, quote, argv, key, public_key)


def provision_and_run(
    owned: Claim, quote: Quote, argv: list[str], key: pathlib.Path, public_key: str,
) -> int:
    started_epoch = time.time()
    started = time.monotonic()
    epoch = int(started_epoch) + HOUR_SECONDS
    deadline = started + (epoch - started_epoch)
    work_deadline = deadline - STOP_RESERVE_SECONDS
    expected_id = None
    attached = False
    result = "controller_failed"
    try:
        # The paid wall starts before the sole mutating create request.
        expected_id = create(owned, quote, epoch)
        report("create", "accepted" if expected_id is not None else "reconciling")
        row = wait_running(owned, quote, expected_id, min(work_deadline, started + START_LIMIT_SECONDS))
        expected_id = base.instance_id(row)
        if expected_id is None:
            raise PilotError("claim_identity_mismatch")
        verified = exact_contract(owned, expected_id, owned.label(epoch))
        if probe.observed_state(verified) != "running" or not matches_hardware(verified):
            raise PilotError("target_hardware_mismatch")
        hourly, stopped_hourly = running_rates(verified, quote)
        host, port = base.endpoint(row)
        attached = True  # attachment may succeed even if the transport reply is lost
        base.attach_key(expected_id, public_key)
        remaining = int(work_deadline - time.monotonic()) - 20
        if remaining <= 0:
            raise PilotError("deadline")
        env = os.environ.copy()
        env.pop("VAST_API_KEY", None)
        env.update({
            "CNOT_VAST_INSTANCE_ID": str(expected_id),
            "CNOT_VAST_SSH_HOST": host,
            "CNOT_VAST_SSH_PORT": str(port),
            "CNOT_VAST_SSH_KEY": str(key),
            "CNOT_PILOT_SOURCE_SHA": owned.source,
            "CNOT_PILOT_STARTED_EPOCH": str(int(started_epoch)),
            "CNOT_PILOT_WORK_DEADLINE_EPOCH": str(epoch - STOP_RESERVE_SECONDS - 20),
            "CNOT_PILOT_MAX_SECONDS": str(remaining),
            "CNOT_PILOT_ALLOCATED_DISK_GB": str(base.DISK_GB),
            "CNOT_PILOT_QUOTED_ACTIVE_USD_PER_HOUR": str(quote.active_hourly),
            "CNOT_PILOT_INSTANCE_ACTIVE_USD_PER_HOUR": str(hourly),
            "CNOT_PILOT_INSTANCE_STORAGE_USD_PER_HOUR": str(stopped_hourly),
            "CNOT_PILOT_STOP_STORAGE_RESERVE_HOURS": str(base.STOPPED_STORAGE_HOURS),
            "CNOT_PILOT_TRANSFER_RESERVE_USD": str(quote.transfer_reserve),
            "CNOT_PILOT_ESTIMATED_UPPER_USD": str(max(hourly, quote.active_hourly)
                + max(stopped_hourly, quote.storage_hourly) * base.STOPPED_STORAGE_HOURS + quote.transfer_reserve),
            "CNOT_PILOT_TRANSFER_DOWNLOAD_GB": str(quote.transfer_download_gb),
            "CNOT_PILOT_TRANSFER_UPLOAD_GB": str(TRANSFER_UPLOAD_GB),
        })
        report("target", "running_price_verified")
        result = run_callback(argv, env, remaining)
    except PilotError as error:
        result = str(error)
    except (base.GateError, probe.ApiFailure, OSError, subprocess.SubprocessError):
        result = "transport_failed"
    finally:
        if attached and expected_id is not None and time.monotonic() + 180 < deadline:
            try:
                if claimed_target(owned, expected_id) is not None:
                    base.detach_key(expected_id, public_key)
            except (PilotError, base.GateError, probe.ApiFailure):
                pass
        stop = stop_claim(owned, deadline, expected_id)
        report("cleanup", stop)
        report("billing", "invoice_pending" if stop != "no_contract_observed" else "no_contract_observed")
    report("result", result)
    return int(result != "passed" or stop != "verified")


def finalize(owned: Claim) -> int:
    stop = stop_claim(owned, time.monotonic() + STOP_RESERVE_SECONDS)
    report("cleanup", stop)
    return int(stop not in {"verified", "no_contract_observed"})


def interrupt(_signum: int, _frame: object) -> None:
    raise PilotError("interrupted")


def main(argv: list[str]) -> int:
    report("checked_at_utc", datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
    try:
        if argv == ["prepare"]:
            return prepare(claim())
        if argv == ["finalize"]:
            if not claim_is_ready():
                report("cleanup", "no_claim")
                return 0
            return finalize(claim())
        if len(argv) >= 3 and argv[:2] == ["run", "--"]:
            signal.signal(signal.SIGTERM, interrupt)
            signal.signal(signal.SIGINT, interrupt)
            return run(claim(), argv[2:])
        raise PilotError("invalid_command")
    except PilotError as error:
        report("result", str(error))
    except (base.GateError, probe.ApiFailure, OSError, subprocess.SubprocessError):
        report("result", "query_or_configuration_failed")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
