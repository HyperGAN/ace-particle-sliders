"""Prepare a pinned, local-only model directory."""

import argparse
from pathlib import Path

from . import CREDIT
from .assets import REVISION, download, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=CREDIT)
    parser.add_argument("action", choices=("download", "verify"))
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    root = (download if args.action == "download" else verify)(args.model_dir)
    print(f"{CREDIT}\nVerified {REVISION} at {root}")


if __name__ == "__main__":
    main()
