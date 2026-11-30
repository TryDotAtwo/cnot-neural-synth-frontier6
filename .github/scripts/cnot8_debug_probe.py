"""Bounded eight-device debug run with a small, allowlisted outcome."""
import json
import os
import pathlib
import statistics
import subprocess
import sys

COLLECTIVE = r"""
import sys
import time
import torch
from torch.cuda import nccl

n = torch.cuda.device_count()
assert n == 8 and torch.version.cuda == '12.8'
def fence():
    for index in range(n):
        torch.cuda.synchronize(index)

def exchange(buffers):
    nccl.reduce(buffers)
    if sys.argv[1] == 'fenced':
        fence()
    nccl.broadcast(buffers)
    fence()
    expected = n * (n + 1) / 2
    for values in buffers:
        assert values[0].item() == expected and values[-1].item() == expected

small = [torch.full((1024,), float(i + 1), device=f'cuda:{i}') for i in range(n)]
exchange(small)
print('small_pass', flush=True)
total = 136_421_807
buffers = [torch.empty(total, device=f'cuda:{i}', dtype=torch.float32) for i in range(n)]
for repeat in range(4):
    for i, b in enumerate(buffers):
        b.fill_(i + 1.)
    fence()
    start = time.monotonic()
    exchange(buffers)
    print('ms=' + str(round(1000 * (time.monotonic() - start))), flush=True)
"""

MODES = {"default": ("unfenced", {}), "single": ("unfenced", {
    "NCCL_PROTO": "Simple", "NCCL_NVLS_ENABLE": "0", "NCCL_MIN_NCHANNELS": "1",
    "NCCL_MAX_NCHANNELS": "1", "NCCL_CUMEM_ENABLE": "0",
})}
MODES["single_fenced"] = ("fenced", MODES["single"][1])


def probe(root: pathlib.Path, status: pathlib.Path) -> None:
    passing = []
    for name, (barrier, settings) in MODES.items():
        env = {**os.environ, **settings}
        with (root / f"nccl-{name}.stdout").open("w") as out, (root / f"nccl-{name}.stderr").open("w") as err:
            try:
                child = subprocess.run([sys.executable, "-c", COLLECTIVE, barrier],
                                       env=env, stdout=out, stderr=err, timeout=90)
            except subprocess.TimeoutExpired:
                (status / f"nccl_{name}_timeout").touch()
                continue
        lines = (root / f"nccl-{name}.stdout").read_text().splitlines()
        samples = [int(line[3:]) for line in lines if line.startswith("ms=") and line[3:].isdigit()]
        if child.returncode or len(samples) != 4:
            phase = "large" if "small_pass" in lines else "small"
            (status / f"nccl_{name}_failed_{phase}").touch()
            continue
        (status / f"nccl_{name}_ok_ms_{round(statistics.median(samples[1:]))}").touch()
        passing.append(name)
    if not passing:
        raise RuntimeError("no checked NCCL mode")
    (root / "mode").write_text(passing[0] + "\n")


def report(root, status, manifest, digest, update, wall_ms):
    from run_a100_training import check_training_report
    data = json.loads((root / f"train-{update}.private.json").read_bytes())
    check_training_report(data, manifest, digest, root / "checkpoints", update - 1, update)
    elapsed = round(float(data["update_seconds"]) * 1000)
    (status / f"update_{update}_ok_ms_{elapsed}_wall_{wall_ms}").touch()


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        _, _, root, status, manifest, digest, update, wall = sys.argv
        report(pathlib.Path(root), pathlib.Path(status), pathlib.Path(manifest), digest, int(update), int(wall))
    else:
        probe(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
