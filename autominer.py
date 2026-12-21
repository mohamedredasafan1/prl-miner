"""Get the most out of one rented GPU (E5/E6). Runs inside the miner image.

1. Detect the card (nvidia-smi): name, compute capability, power limit now / max.
2. Raise the power limit to the card's maximum when the host allows it (many containers don't; logged either way).
3. Benchmark each candidate miner for BENCH_MIN minutes on the real pool, each under its own worker name
   (WORKER_<miner>). The controller compares POOL-ACCEPTED hashrate per worker (the brief's rule: shares, not the
   miner's own number) and may write the winner to /run/po/winner. Without it we fall back to the miner's own report.
4. Mine with the winner and restart it if it dies. Print one `PO_STATUS {json}` line a minute for the controller, with
   the miner's newest log lines, so a miner that runs but earns nothing explains itself.
5. MAX_RUN_MIN after the first start: stop mining and destroy this rental from the inside (Vast gives every container
   its own API key), whatever happened to the controller. The start time is kept on disk, so a restart does not reset it.

UNTESTED on a GPU: first real run is the Phase 4 benchmark. Pure functions are unit-tested in tests/test_autominer.py.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

BIN = Path(os.environ.get("MINER_DIR", "/opt/miners"))
WINNER_FILE = Path("/run/po/winner")
START_FILE = Path(os.environ.get("PO_START_FILE", "/var/tmp/po_started"))
VAST_API = "https://console.vast.ai/api/v0/instances/{}/"
KRYPTEX_TLS_PORT = 8048

# 0%-fee miners first; krig last (it has a dev-fee pool).
CANDIDATES = {
    "sm_120": ["bpm", "tominer", "krig-miner"],
    "sm_100": ["tominer", "krig-miner"],
    "sm_90": ["tominer", "krig-miner"],
    "sm_89": ["tominer", "krig-miner"],
    "sm_86": ["tominer", "krig-miner"],
    "other": ["krig-miner"],
}
API_PORT = {"tominer": 4068, "krig-miner": 12000}


def arch(compute_cap: str) -> str:
    """'12.0' -> 'sm_120'; '8.9' -> 'sm_89'."""
    m = re.match(r"^\s*(\d+)\.(\d+)", compute_cap or "")
    if not m:
        return "other"
    a = f"sm_{m.group(1)}{m.group(2)}"
    return a if a in CANDIDATES else ("sm_120" if a == "sm_121" else "other")


def pool_for(miner: str, pool: str) -> str:
    """krig-miner exits (code 64) unless a Kryptex pool is given as stratum+ssl:// (seen on a rented 4090, 2026-12-21)."""
    m = re.match(r"^(?:stratum\+tcp://)?([\w.-]+\.kryptex\.network):\d+$", pool)
    return f"stratum+ssl://{m.group(1)}:{KRYPTEX_TLS_PORT}" if miner == "krig-miner" and m else pool


def command(miner: str, pool: str, wallet: str, worker: str) -> list[str]:
    """CLI as documented in each miner's README (pinned versions in the Dockerfile)."""
    if miner == "bpm":
        return [str(BIN / "bpm"), "--pool", pool, "--wallet", wallet, "--worker", worker]
    if miner == "tominer":
        return [str(BIN / "tominer"), "-o", pool, "-u", f"{wallet}.{worker}", "-a", f"127.0.0.1:{API_PORT['tominer']}"]
    if miner == "krig-miner":
        return [str(BIN / "krig-miner"), "--url", pool_for(miner, pool), "--user", f"{wallet}/{worker}",
                "--api-port", str(API_PORT["krig-miner"]), "--no-tui"]
    raise ValueError(miner)


def parse_tominer_summary(doc: dict) -> float | None:
    """tominer GET /summary -> hashrate_15m (H/s) or hashrate_1m; returns TH/s."""
    for k in ("hashrate_15m", "hashrate_1m"):
        v = doc.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return v / 1e12
    return None


_HR = re.compile(r"([\d.]+)\s*(TH|GH|PH)/s", re.I)


def parse_log_hashrate(lines: list[str]) -> float | None:
    """Last 'NNN TH/s' figure in the miner's log (fallback for miners without an API); returns TH/s."""
    for line in reversed(lines):
        m = _HR.findall(line)
        if m:
            val, unit = m[-1]
            return float(val) * {"GH": 1e-3, "TH": 1.0, "PH": 1e3}[unit.upper()]
    return None


def gpu_info() -> dict:
    q = "name,compute_cap,power.limit,power.max_limit,clocks.max.sm"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    gpus = []
    for line in out:
        name, cc, pl, plmax, sm = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "compute_cap": cc, "power_limit_w": float(pl), "power_max_w": float(plmax), "sm_mhz": sm})
    return {"gpus": gpus, "count": len(gpus)}


def raise_power(info: dict) -> list[str]:
    msgs = []
    for i, g in enumerate(info["gpus"]):
        if g["power_limit_w"] < g["power_max_w"]:
            r = subprocess.run(["nvidia-smi", "-i", str(i), "-pl", str(int(g["power_max_w"]))], capture_output=True, text=True)
            msgs.append(f"gpu{i} power {g['power_limit_w']}->{g['power_max_w']}: {'ok' if r.returncode == 0 else 'denied'}")
    return msgs


def status(**kw) -> None:
    line = json.dumps({"ts": time.time(), **kw})
    wallet = os.environ.get("WALLET")
    print("PO_STATUS " + (line.replace(wallet, "<wallet>") if wallet else line), flush=True)


def gpu_now() -> dict:
    """Clocks, power, load and temperature of the first GPU: shows a throttled or shared card at once."""
    q = "clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu"
    try:
        v = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0].split(",")
        return dict(zip(("sm_mhz", "mem_mhz", "watts", "load", "temp"), (x.strip() for x in v)))
    except Exception:
        return {}


def started_at() -> float:
    """First start of this rental; survives container restarts."""
    try:
        return float(START_FILE.read_text())
    except (OSError, ValueError):
        t = time.time()
        try:
            START_FILE.parent.mkdir(parents=True, exist_ok=True)
            START_FILE.write_text(str(t))
        except OSError:
            pass
        return t


def self_destroy() -> bool:
    """Ask Vast to destroy this instance with the container's own key. False when that is impossible here."""
    iid, key = os.environ.get("CONTAINER_ID"), os.environ.get("CONTAINER_API_KEY")
    if not iid or not key:
        status(phase="self_destroy", ok=False, error="no CONTAINER_ID or CONTAINER_API_KEY")
        return False
    try:
        r = urllib.request.Request(VAST_API.format(int(iid)), method="DELETE", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(r, timeout=20) as resp:
            ok = bool(json.loads(resp.read()).get("success"))
        status(phase="self_destroy", ok=ok)
        return ok
    except Exception as e:  # never print the request: it carries the key
        status(phase="self_destroy", ok=False, error=type(e).__name__, http=getattr(e, "code", None))
        return False


_CURRENT: dict = {"p": None}
_OVER = threading.Event()


def deadline(max_min: float) -> None:
    """Thread: at the deadline stop the miner, then retry the destroy every minute until the machine is gone."""
    time.sleep(max(0.0, started_at() + max_min * 60 - time.time()))
    _OVER.set()
    status(phase="deadline", max_run_min=max_min)
    p = _CURRENT["p"]
    if p is not None and p.poll() is None:
        p.terminate()
    while not self_destroy():
        time.sleep(60)


def miner_rate(miner: str, log: list[str]) -> float | None:
    if miner in API_PORT:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{API_PORT[miner]}/summary", timeout=5) as r:
                v = parse_tominer_summary(json.loads(r.read()))
                if v:
                    return v
        except Exception:
            pass
    return parse_log_hashrate(log)


def run_for(miner: str, pool: str, wallet: str, worker: str, seconds: float | None) -> float | None:
    """Run one miner; return its last reported TH/s. seconds=None runs until it exits."""
    p = subprocess.Popen(command(miner, pool, wallet, worker), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    _CURRENT["p"] = p
    log: deque[str] = deque(maxlen=200)

    def read() -> None:                      # in a thread: readline() blocks for as long as the miner stays silent
        for line in p.stdout:
            log.append(line.rstrip())
    threading.Thread(target=read, daemon=True).start()
    t0 = time.time(); last = t0; rate = None
    while p.poll() is None and not _OVER.is_set() and (seconds is None or time.time() - t0 < seconds):
        time.sleep(1)
        if time.time() - last >= 60:
            rate = miner_rate(miner, list(log)) or rate
            status(phase="bench" if seconds else "mine", miner=miner, worker=worker, th_s_reported=rate, up_s=int(time.time() - t0),
                   gpu=gpu_now(), log=[x[:220] for x in list(log)[-6:]])
            last = time.time()
    rate = miner_rate(miner, list(log)) or rate
    if p.poll() is not None:                 # the miner exited by itself: keep the reason (krig crashed silently once)
        time.sleep(1)                        # let the reader thread drain the last lines
        status(phase="exited", miner=miner, code=p.returncode, up_s=int(time.time() - t0), tail=list(log)[-25:])
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
    return rate


def main() -> int:
    pool, wallet, worker = os.environ["POOL_URL"], os.environ["WALLET"], os.environ.get("WORKER", "po")
    bench_s = float(os.environ.get("BENCH_MIN", "10")) * 60
    max_min = float(os.environ.get("MAX_RUN_MIN") or 0)
    if max_min > 0:
        threading.Thread(target=deadline, args=(max_min,), daemon=True).start()
    info = gpu_info()
    a = arch(info["gpus"][0]["compute_cap"]) if info["gpus"] else "other"
    status(phase="detect", arch=a, **info)
    if os.environ.get("ALLOW_POWER_RAISE", "1") == "1":
        status(phase="power", results=raise_power(info))
    cands = [m for m in (os.environ.get("MINERS") or "").split(",") if m] or CANDIDATES[a]
    cands = [m for m in cands if (BIN / m).exists()]
    results = {}
    if len(cands) > 1:
        for m in cands:
            if _OVER.is_set():
                break
            results[m] = run_for(m, pool, wallet, f"{worker}_{m.replace('-', '')}", bench_s)
            status(phase="bench_done", miner=m, th_s_reported=results[m])
    winner = WINNER_FILE.read_text().strip() if WINNER_FILE.exists() else None
    if winner not in cands:
        winner = max(results, key=lambda m: results[m] or 0) if results else cands[0]
    status(phase="winner", miner=winner, reported=results)
    while not _OVER.is_set():  # mine; restart on exit (kill rule 1 is enforced by the controller from pool-side shares)
        run_for(winner, pool, wallet, f"{worker}_{winner.replace('-', '')}", None)
        status(phase="restart", miner=winner)
        time.sleep(5)
    while True:                              # past the deadline: the other thread is destroying this machine
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
