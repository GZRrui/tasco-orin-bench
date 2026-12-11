"""Timestamp Jetson power samples and summarize a trtexec inference window."""

import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
from threading import Thread
import time


POWER = re.compile(r"\bVDD_IN\s+(\d+)(?:mW)?(?:/|\s|$)")


def collect_power(log, action):
    proc = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=subprocess.PIPE,
                            text=True, bufsize=1)
    samples = []

    def read():
        with log.open("w", encoding="utf-8") as handle:
            for line in proc.stdout:
                now = time.monotonic()
                handle.write(f"{now:.6f} {line}")
                match = POWER.search(line)
                if match:
                    samples.append((now, int(match[1]) / 1000))

    reader = Thread(target=read)
    reader.start()
    try:
        result = action()
    finally:
        proc.terminate()
        proc.wait()
        reader.join()
    if len(samples) < 2:
        raise RuntimeError(f"no usable VDD_IN samples in {log}")
    return samples, result


def run_inference(command, log):
    start = None
    with log.open("w", encoding="utf-8") as handle:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                if start is None and "Starting inference" in line:
                    start = time.monotonic()
                handle.write(line)
            if proc.wait():
                raise RuntimeError(f"trtexec failed, see {log}")
    if start is None:
        raise RuntimeError(f"inference start marker missing in {log}")
    return start


def summarize(rows, power, idle, start):
    if len(rows) < 2:
        raise RuntimeError("trtexec reported too few timed inferences")
    first = min(row["startH2dMs"] for row in rows) / 1000
    last = max(row["endD2hMs"] for row in rows) / 1000
    duration = last - first
    steady = [watts for t, watts in power if start + first <= t <= start + last]
    if duration <= 0 or len(steady) < 2:
        raise RuntimeError("cannot align the power log with the timed inference window")
    p_run = statistics.mean(steady)
    p_idle = statistics.mean(watts for _, watts in idle)
    compute = [row["computeMs"] for row in rows]
    percentiles = statistics.quantiles(compute, n=100, method="inclusive")
    mean_compute = statistics.mean(compute)
    return dict(frames=len(rows), timed_seconds=duration, steady_power_samples=len(steady),
                throughput_fps=len(rows) / duration, compute_ms_mean=mean_compute,
                compute_ms_p50=percentiles[49], compute_ms_p95=percentiles[94], compute_ms_p99=percentiles[98],
                P_run_W=p_run, P_idle_W=p_idle, E_total_mJ_per_tile=1000 * p_run * duration / len(rows),
                E_inc_mJ_per_tile=1000 * (p_run - p_idle) * duration / len(rows),
                paper_comparable_E_total_mJ=p_run * mean_compute)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trtexec")
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    times = output / "times.json"
    command = [args.trtexec, f"--loadEngine={args.engine}", "--infStreams=1", "--noDataTransfers",
               "--warmUp=2000", "--duration=30", "--iterations=1000", "--percentile=50,95,99",
               f"--exportTimes={times}"]
    idle, _ = collect_power(output / "idle_power.log", lambda: time.sleep(5))
    power, start = collect_power(output / "run_power.log",
                                 lambda: run_inference(command, output / "run.log"))
    rows = json.loads(times.read_text(encoding="utf-8"))
    payload = json.dumps(summarize(rows, power, idle, start), indent=2)
    (output / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
