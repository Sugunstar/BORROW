#!/usr/bin/env python3
"""Watch a Kaggle kernel run; stop it on errors, stalls, or an excessive queue.

Usage:
  flock /tmp/opencode/gpu python scripts/kaggle_e2e/watch.py maakio/borrow-e2e \
      --queue-max 45 --stall-max 8 --poll 30

Exit codes: 0 complete, 1 error, 2 queue timeout, 3 stall.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ERROR_MARKERS = (
    "FAILED:",
    "Traceback (most recent call last)",
    "CUDA out of memory",
    "No space left on device",
    "RuntimeError:",
    "Segmentation fault",
    "Killed",
)


def run(cmd, timeout=120):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def kernel_status(slug):
    result = run(["kaggle", "kernels", "status", slug])
    text = (result.stdout + result.stderr).strip()
    match = re.search(r"KernelWorkerStatus\.(\w+)", text)
    return (match.group(1).upper() if match else "UNKNOWN"), text


def kernel_logs(slug):
    result = run(["kaggle", "kernels", "logs", slug], timeout=180)
    return (result.stdout + result.stderr).strip()


def stop_kernel(slug):
    run(["kaggle", "kernels", "delete", slug, "-y"], timeout=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("slug", help="owner/kernel-slug")
    parser.add_argument("--queue-max", type=int, default=45, help="minutes before a queued run is dropped")
    parser.add_argument("--stall-max", type=int, default=8, help="minutes without new logs before a run is dropped")
    parser.add_argument("--poll", type=int, default=30, help="seconds between checks")
    parser.add_argument("--output", default="/tmp/opencode/borrow-e2e", help="artifact download directory")
    args = parser.parse_args()

    queued_since = time.time()
    last_log = ""
    last_change = time.time()
    previous_status = None
    unknown = 0

    while True:
        status, raw = kernel_status(args.slug)
        now = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {status}", flush=True)

        if status != previous_status:
            previous_status = status
            if status == "RUNNING":
                # A long queue must not count against the stall timer.
                last_log, last_change = "", now

        if status == "COMPLETE":
            Path(args.output).mkdir(parents=True, exist_ok=True)
            run(["kaggle", "kernels", "output", args.slug, "-p", args.output, "-q"], timeout=300)
            print(kernel_logs(args.slug)[-6000:], flush=True)
            print(f"artifacts: {args.output}", flush=True)
            return 0

        if status in ("ERROR", "FAILED", "CANCELED"):
            print(kernel_logs(args.slug)[-8000:], flush=True)
            return 1

        if status == "QUEUED":
            if now - queued_since > args.queue_max * 60:
                print(f"queue timeout after {args.queue_max}m; deleting run", flush=True)
                stop_kernel(args.slug)
                return 2
        elif status == "RUNNING":
            queued_since = now
            text = kernel_logs(args.slug)
            if text != last_log:
                last_log = text
                last_change = now
            if any(marker in text for marker in ERROR_MARKERS):
                print("error marker in logs; stopping run", flush=True)
                print(text[-8000:], flush=True)
                stop_kernel(args.slug)
                return 1
            if now - last_change > args.stall_max * 60:
                print(f"no log progress for {args.stall_max}m; stopping run", flush=True)
                print(text[-4000:], flush=True)
                stop_kernel(args.slug)
                return 3
        else:
            unknown += 1
            if unknown >= 5:
                print(f"status unknown repeatedly: {raw}", flush=True)
                return 1

        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
