# Simulate Keyboard SDK

Thin SDK for other game test scripts. Backed by Interception scancode injection.

| Item | Path |
|------|------|
| Module | `simulate_keyboard.py` (repo root) |
| DLL | `vendor/interception.dll` |
| Version | `simulate_keyboard.__version__` → `1.0.0` |

Must run on **Windows Python** (not WSL). Driver already installed on this machine.

---

## Import

```python
from simulate_keyboard import (
    Keyboard,
    create,
    is_ready,
    available_keys,
    SimulateKeyboardError,
    ErrorCode,
)
```

If your script is not in the repo root:

```python
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # adjust
sys.path.insert(0, str(ROOT))

from simulate_keyboard import Keyboard
```

---

## API for game adapters

```python
# Preflight (harness / CI gate)
if not is_ready():
    raise SystemExit("keyboard SDK not ready")

with Keyboard() as kb:          # or: kb = create()
    kb.tap("w")                 # click
    kb.down("w"); kb.up("w")    # press / release
    kb.hold("w", 0.5)           # hold 0.5s
    kb.chord("shift", "w")      # combo
    kb.sequence(["w", "a", "s", "d"])
```

Focus the game window **before** sending keys.

### Errors

Catch one base type; branch on `exc.code`:

```python
try:
    with Keyboard() as kb:
        kb.tap("w")
except SimulateKeyboardError as exc:
    # exc.code is ErrorCode.DRIVER_NOT_READY / DLL_NOT_FOUND / ...
    print(exc.code, exc.message)
```

| Code | Meaning |
|------|---------|
| `UNSUPPORTED_PLATFORM` | Not Windows Python |
| `DLL_NOT_FOUND` | Missing `vendor/interception.dll` |
| `DRIVER_NOT_READY` | Driver not installed / no reboot / session closed |
| `UNKNOWN_KEY` | Bad key name |
| `SEND_FAILED` | `interception_send` failed |

---

## Minimal game-test adapter

```python
"""games/my_game/keyboard_adapter.py"""
from simulate_keyboard import Keyboard, SimulateKeyboardError

class MyGameKeyboard:
    def __init__(self):
        self._kb = Keyboard()

    def move_forward(self, seconds: float = 0.5) -> None:
        self._kb.hold("w", seconds)

    def jump(self) -> None:
        self._kb.tap("space")

    def close(self) -> None:
        self._kb.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
```

---

## Related: mouse SDK

Mouse is a sibling module: [`simulate_mouse.py`](../simulate_mouse.py) — see [SIMULATE_MOUSE_SDK.md](SIMULATE_MOUSE_SDK.md).

## Not included (by design)

- Gamepad  
- Anti-cheat bypass  
- Auto focus / window attach  
- Integration with `game_agent_harness.input_service` lease / guard  

This keyboard SDK only **sends real keyboard scancodes**.
