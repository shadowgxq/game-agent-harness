"""Foreground visual acceptance run with the isolated Windows desktop dependencies."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]


def main():
    from game_agent_harness.maple_task import add_task_arguments, run_task

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_task_arguments(parser)
    args = parser.parse_args()
    os.chdir(ROOT)
    return run_task(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"任务停止，{exc}", file=sys.stderr)
        raise SystemExit(1)
