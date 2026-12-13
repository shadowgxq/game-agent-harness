"""Read the controller's own Windows integrity level. No target process access."""
import ctypes
from ctypes import wintypes


def controller_rid() -> int:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    security = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    security.GetSidSubAuthorityCount.restype = ctypes.POINTER(ctypes.c_ubyte)
    security.GetSidSubAuthority.restype = ctypes.POINTER(wintypes.DWORD)
    token = wintypes.HANDLE()
    if not security.OpenProcessToken(ctypes.c_void_p(kernel.GetCurrentProcess()), 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        security.GetTokenInformation(token, 25, None, 0, ctypes.byref(size))  # TokenIntegrityLevel
        if not size.value:
            raise ctypes.WinError(ctypes.get_last_error())
        label = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 25, label, len(label), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        sid = ctypes.c_void_p.from_buffer(label)
        if not security.IsValidSid(sid):
            raise OSError("Invalid controller integrity SID")
        count = security.GetSidSubAuthorityCount(sid)[0]
        if not count:
            raise OSError("Missing controller integrity RID")
        return int(security.GetSidSubAuthority(sid, count - 1)[0])
    finally:
        kernel.CloseHandle(token)


def require_desktop_level(rid: int) -> None:
    if rid < 0x2000:
        raise PermissionError(
            f"控制进程完整性级别过低 (0x{rid:X})，无法向普通桌面应用可靠发送键鼠。"
            "请核对 Python 可执行文件的完整性标签，使用普通用户的中完整性解释器。无需管理员权限。"
        )


def require_input_level(rid: int, kind: str, *, allow_high: bool = False) -> None:
    """Check the actual sender. Never request elevation or change Windows policy."""
    require_desktop_level(rid)
    if rid == 0x2000:
        return
    if rid == 0x3000 and allow_high is True and kind == "single_player":
        return
    raise PermissionError(
        f"input_integrity_not_allowed (0x{rid:X})，请使用普通用户的中完整性解释器。"
    )
