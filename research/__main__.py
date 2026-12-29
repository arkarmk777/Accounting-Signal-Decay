"""One entry point for offline exploration and private reproduction."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    commands = {
        "build": ["build.py"],
        "test": ["-m", "unittest", "discover", "-s", "tests", "-v"],
        "demo": ["-m", "research.demo"],
        "run": ["-m", "research.run"],
        "export": ["-m", "research.export"],
    }
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run from the repository root. Use run --help or export --help to see private data options.",
    )
    parser.add_argument("command", choices=commands)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run this command from the repository root")
    raise SystemExit(subprocess.call([sys.executable, *commands[args.command], *args.options]))


if __name__ == "__main__":
    main()
