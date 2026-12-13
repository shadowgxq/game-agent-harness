"""Windows launcher for the isolated desktop interpreter and the runtime fallback."""
import sys
from pathlib import Path
from tkinter import messagebox

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
if sys.flags.no_site:
    sys.path.insert(1, str(root / "bin/input-py313"))

if __name__ == "__main__":
    try:
        from game_agent_harness.workbench import main

        main()
    except Exception as exc:
        messagebox.showerror("Game Agent", f"工作台启动失败。请检查本机依赖与 Windows 运行手册。\n{exc}")
        raise
