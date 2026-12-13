"""End-to-end mouse availability check for simulate_mouse SDK."""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulate_mouse import (  # noqa: E402
    Mouse,
    SimulateMouseError,
    __version__,
    create,
    is_ready,
)

user32 = ctypes.windll.user32


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def cursor_pos() -> tuple[int, int]:
    pt = POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        raise OSError("GetCursorPos failed")
    return int(pt.x), int(pt.y)


def main() -> int:
    report: list[str] = []
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        status = "PASS" if cond else "FAIL"
        if not cond:
            ok = False
        line = f"[{status}] {name}" + (f" — {detail}" if detail else "")
        report.append(line)
        print(line)

    print(f"simulate_mouse {__version__}")
    print(f"platform={sys.platform}")

    # 1) preflight
    ready = is_ready()
    check("is_ready()", ready)

    if not ready:
        Path(ROOT / "MOUSE_VERIFY_RESULT.txt").write_text(
            "\n".join(report) + "\nSTATUS=FAILED_NOT_READY\n",
            encoding="utf-8",
        )
        return 1

    # 2) open session
    try:
        m = create()
        check("create()", True, f"device={m.device}")
    except SimulateMouseError as exc:
        check("create()", False, str(exc))
        Path(ROOT / "MOUSE_VERIFY_RESULT.txt").write_text(
            "\n".join(report) + "\nSTATUS=FAILED_CREATE\n",
            encoding="utf-8",
        )
        return 1

    try:
        # 3) relative move — GetCursorPos goes through Windows pointer
        # acceleration, so pixel deltas rarely match raw (dx,dy) 1:1.
        # Availability criterion: cursor moved, and signs match.
        x0, y0 = cursor_pos()
        dx, dy = 40, -25
        m.move_relative(dx, dy)
        time.sleep(0.05)
        x1, y1 = cursor_pos()
        got_dx, got_dy = x1 - x0, y1 - y0
        moved = abs(got_dx) >= 5 or abs(got_dy) >= 5
        sign_x_ok = (got_dx == 0 and dx == 0) or (got_dx > 0) == (dx > 0)
        sign_y_ok = (got_dy == 0 and dy == 0) or (got_dy > 0) == (dy > 0)
        rel_ok = moved and sign_x_ok and sign_y_ok
        check(
            "move_relative",
            rel_ok,
            f"from=({x0},{y0}) to=({x1},{y1}) delta=({got_dx},{got_dy}) "
            f"raw=({dx},{dy}) (OS acceleration may amplify)",
        )

        # undo relative move so desktop doesn't drift much
        m.move_relative(-dx, -dy)
        time.sleep(0.03)

        # 4) absolute move
        target_x, target_y = 200, 150
        m.move_absolute(target_x, target_y)
        time.sleep(0.08)
        ax, ay = cursor_pos()
        abs_ok = abs(ax - target_x) <= 5 and abs(ay - target_y) <= 5
        check(
            "move_absolute",
            abs_ok,
            f"cursor=({ax},{ay}) target=({target_x},{target_y})",
        )

        # 5) click / button pair (send-level; no window listener required)
        m.click("left")
        check("click(left)", True, "send returned without error")
        m.click("right")
        check("click(right)", True, "send returned without error")
        m.down("left")
        held = "left" in m.held_buttons
        m.up("left")
        check("down/up(left)", held and "left" not in m.held_buttons, f"held_after_down={held}")

        # 6) scroll (send-level)
        m.scroll(-1)
        m.scroll(1)
        check("scroll", True, "send returned without error")

        # 7) restore cursor roughly near start of absolute test region
        m.move_absolute(x0, y0)
        time.sleep(0.05)

    except SimulateMouseError as exc:
        check("runtime", False, str(exc))
    finally:
        m.close()
        check("close()", True)

    status = "STATUS=OK" if ok else "STATUS=FAILED"
    report.append(status)
    out = ROOT / "MOUSE_VERIFY_RESULT.txt"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(status)
    print(f"wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
