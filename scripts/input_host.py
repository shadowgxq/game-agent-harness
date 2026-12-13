"""Local Windows input host. Default invocation never sends input."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bin/input-py313")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--live-input", action="store_true", help="Operate only the dedicated test window")
    args = parser.parse_args()
    os.chdir(ROOT)
    from game_agent_harness.task_input import preflight_input

    identity = preflight_input()
    # Verify the isolated runtime without initializing a camera or creating a window.
    from importlib import import_module
    for module in ("tkinter", "yaml", "numpy", "cv2", "dxcam"):
        import_module(module)
    print(json.dumps({"controller_pid": os.getpid(), "worker": identity, "input_sent": False}), flush=True)
    if not args.live_input:
        return 0
    from game_agent_harness.desktop_input_check import run_check

    return run_check(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"输入服务未启动，{exc}", file=sys.stderr)
        raise SystemExit(1)
