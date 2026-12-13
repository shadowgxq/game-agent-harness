# Simulate Mouse SDK

Thin SDK for mouse injection via **the same Interception driver** as the keyboard SDK.

| Item | Path |
|------|------|
| Module | `simulate_mouse.py` (repo root) |
| DLL | `vendor/interception.dll` (shared) |
| Version | `1.0.0` |

Windows Python only (not WSL).

---

## How it works

```
your game test
    → Mouse.move_relative / click / scroll
    → interception.dll  (mouse device index)
    → Interception filter driver
    → game (closer to real mouse than SendInput alone)
```

| Call | Typical use |
|------|-------------|
| `move_relative(dx, dy)` | FPS look / camera / Raw Input style |
| `move_absolute(x, y)` | UI click at screen pixel |
| `click` / `down` / `up` | LMB RMB MMB x1 x2 |
| `scroll(notches)` | Wheel |
| `drag_relative` / `drag_absolute` | Drag gestures |

---

## Import

```python
from simulate_mouse import Mouse, create, is_ready, SimulateMouseError
```

---

## API

```python
if not is_ready():
    raise SystemExit("mouse SDK not ready")

with Mouse() as m:
    m.move_relative(40, -10)   # relative
    m.move_absolute(500, 300)  # screen pixels → absolute
    m.click("left")
    m.click("right")
    m.down("left"); m.up("left")
    m.double_click()
    m.scroll(-2)               # toward user
    m.drag_relative(100, 0, button="left", steps=10)
```

Focus the target window first for game input.

### Errors

Same pattern as keyboard: catch `SimulateMouseError`, branch on `exc.code`.

| Code | Meaning |
|------|---------|
| `UNSUPPORTED_PLATFORM` | Not Windows Python |
| `DLL_NOT_FOUND` | Missing DLL |
| `DRIVER_NOT_READY` | Driver / context |
| `UNKNOWN_BUTTON` | Bad button name |
| `SEND_FAILED` | send failed |

---

## Verify on this machine

```powershell
cd C:\Users\shadow\Desktop\game-agent-harness
py -3 verify_mouse.py
```

Expect `STATUS=OK` and `MOUSE_VERIFY_RESULT.txt`. Absolute move is pixel-exact; relative move is checked for direction (Windows pointer acceleration changes pixel size).

---

## Keyboard + mouse together

```python
from simulate_keyboard import Keyboard
from simulate_mouse import Mouse

with Keyboard() as kb, Mouse() as mouse:
    kb.hold("w", 0.5)
    mouse.move_relative(30, 0)
    mouse.click("left")
```

Two contexts are fine; both use the same installed driver.
