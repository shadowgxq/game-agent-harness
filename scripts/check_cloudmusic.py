"""One-shot check for the currently authorized CloudMusic window and layout."""

import ctypes as c
from contextlib import closing
from ctypes import wintypes as w
import time
import sys
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "reports/music_deps313"))
from game_agent_harness.input_integrity import controller_rid, require_desktop_level
from game_agent_harness.win32_input import _RealWin32Api, _Win32Input, _KeyboardInput, _InputUnion
from game_agent_harness.window_locator import enable_per_monitor_dpi_awareness
from PIL import ImageGrab
import numpy as np

H = None
owner = None
log = {}
u = c.windll.user32


def ensure(ok, why):
    if not ok:
        raise RuntimeError(why)


def geometry():
    pid = w.DWORD()
    u.GetWindowThreadProcessId(H, c.byref(pid))
    ensure(pid.value == owner and u.IsWindowVisible(H), "网易云音乐已关闭或重启")
    r, pt = w.RECT(), w.POINT()
    ensure(u.GetClientRect(H, c.byref(r)) and u.ClientToScreen(H, c.byref(pt)), "窗口不可用")
    ensure((r.right, r.bottom) == (1321, 940), "窗口尺寸已改变")
    return pt.x, pt.y


def guard(origin):
    ensure(not u.GetAsyncKeyState(123) & 32768, "F12")
    ensure(u.GetForegroundWindow() == H and origin == geometry(), "窗口移动或失焦")
    ensure(not any(u.GetAsyncKeyState(k) & 32768 for k in (1, 2, 16, 17, 18, 91, 92)), "键鼠忙")
    x, y = origin
    ensure(u.GetAncestor(u.WindowFromPoint(w.POINT(x + 505, y + 45)), 2) == H, "搜索框被遮挡")


def run():
    global H, owner
    ensure(sys.argv[1:] in (["--preflight"], ["--live-input"]), "请指定 --preflight 或 --live-input")
    enable_per_monitor_dpi_awareness()
    log["rid"] = controller_rid()
    require_desktop_level(log["rid"])
    ensure(log["rid"] == 8192, "请以普通用户启动")
    u.FindWindowW.restype = w.HWND
    H = u.FindWindowW("OrpheusBrowserHost", None)
    ensure(H, "请打开网易云音乐桌面版")
    pid = w.DWORD()
    u.GetWindowThreadProcessId(H, c.byref(pid))
    owner = pid.value
    import subprocess

    names = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "(Get-Process -Name cloudmusic -ErrorAction Ignore).Id",
        ],
        timeout=5,
    )
    ensure(str(owner).encode() in names.split(), "未确认网易云音乐窗口")
    geometry()
    if sys.argv[1:] == ["--preflight"]:
        print("仅完成窗口和控制进程检查，未发出输入。", log)
        return
    print("仅操作网易云音乐搜索框。若未激活，请点一下网易云音乐顶部空白处。F12 停止。", flush=True)
    u.SetForegroundWindow(H)
    end = time.monotonic() + 25
    while u.GetForegroundWindow() != H:
        ensure(time.monotonic() < end and not u.GetAsyncKeyState(123) & 32768, "未激活")
        time.sleep(0.05)
    time.sleep(0.45)
    origin = geometry()
    guard(origin)
    with closing(_RealWin32Api()) as api:
        search(api, origin)


def search(api, origin):
    x, y = origin

    def toolbar():
        guard(origin)
        pic = ImageGrab.grab((x + 35, y + 15, x + 685, y + 75), all_screens=True)
        guard(origin)
        img = np.asarray(pic)
        ensure(
            (img[15:45, 10:39, 0] > 210).mean() > 0.8
            and (img[15:45, 10:39, 1] < 135).mean() > 0.4
            and img[10:50, 320:635].mean() > 205
            and (img[15:45, 330:365, 1] < 195).sum() > 40,
            "未识别浅色网易云搜索框",
        )
        return img[14:46, 366:617, 1].copy()

    initial = toolbar()
    ensure((initial < 123).sum() < 35, "搜索框已有内容，请先清空")
    guard(origin)
    ensure(api.send_mouse_move(x + 505, y + 45) == 1, "鼠标移动失败")
    time.sleep(0.09)
    guard(origin)
    log["cursor_matched"] = api.cursor_at_target(H, x + 505, y + 45)
    ensure(log["cursor_matched"], "鼠标未到位")
    ensure(api.send_left_button(is_up=False) == 1, "鼠标按下失败")
    ensure(api.send_left_button(is_up=True) == 1, "鼠标释放失败")
    log["click_submitted"] = True
    time.sleep(0.32)
    before = toolbar()
    # Chinese text needs Unicode input. Physical Enter uses the keyboard SDK.
    events = (_Win32Input * 4)(
        *(
            _Win32Input(type=1, union=_InputUnion(ki=_KeyboardInput(wScan=ord(ch), dwFlags=flag)))
            for ch in "晴天"
            for flag in (4, 6)
        )
    )
    guard(origin)
    u.SendInput.argtypes = [c.c_uint32, c.POINTER(_Win32Input), c.c_int]
    u.SendInput.restype = c.c_uint32
    log["unicode_events"] = u.SendInput(4, events, c.sizeof(_Win32Input))
    ensure(log["unicode_events"] == 4, "按键输入失败")
    time.sleep(0.45)
    after = toolbar()
    log["text_appeared"] = bool(
        (after[:, :55] < 125).sum() > 55 and (after[:, :55] < 125).sum() > (before[:, :55] < 125).sum() + 28
    )
    ensure(log["text_appeared"], "未检测到新文字，停止")
    guard(origin)
    ensure(api.send_key_event(13, is_key_up=False) == 1, "回车按下失败")
    ensure(api.send_key_event(13, is_key_up=True) == 1, "回车释放失败")
    log["enter_submitted"] = True
    print("请核对搜索结果中的“晴天”。")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        log["error"] = str(exc)
        print(exc)
        sys.exit(1)
    finally:
        if sys.argv[1:] == ["--live-input"]:
            dest = ROOT / "reports" / f"music_check_{time.time_ns()}.json"
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")
