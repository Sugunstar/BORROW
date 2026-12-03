#!/usr/bin/env python3
"""Build the self-contained Kaggle E2E script and its kernel metadata.

Usage: python scripts/kaggle_e2e/build.py [--profile inkling-mini-200k]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SERVER = ROOT / "borrow_serv.py"
HARNESS = HERE / "harness.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="inkling-mini-200k")
    parser.add_argument("--long-tokens", type=int, default=0)
    parser.add_argument("--id", default="maakio/borrow-e2e")
    parser.add_argument("--title", default="Borrow E2E")
    args = parser.parse_args()

    source = SERVER.read_text(encoding="utf-8")
    source = source.split('\nif __name__ == "__main__":', 1)[0]
    harness = HARNESS.read_text(encoding="utf-8")
    harness = harness.replace('os.environ.get("BORROW_PROFILE", "inkling-mini-200k")',
                              f'os.environ.get("BORROW_PROFILE", "{args.profile}")')
    harness = harness.replace("LONG_TOKENS = 0", f"LONG_TOKENS = {args.long_tokens}")
    (HERE / "e2e.py").write_text(source + "\n\n" + harness, encoding="utf-8")

    metadata = {
        "id": args.id,
        "title": args.title,
        "code_file": "e2e.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (HERE / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"built e2e.py for profile {args.profile} (needle {args.long_tokens}); kernel {args.id}")


if __name__ == "__main__":
    main()
