"""Compare offline MapleStory N keyboard settings against locally labelled key faces."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from .knowledge import _read_key_preset, _read_text

# Normalized coordinates relative to the light keyboard panel (1240 x 458).
# (top of key row, center of first key, consecutive physical key names).
_ROWS = (
    (36, 50, "esc"), (36, 182, "f1 f2 f3 f4"), (36, 480, "f5 f6 f7 f8"),
    (36, 778, "f9 f10 f11 f12"), (36, 1058, "printscreen scrolllock pause"),
    (112, 50, "grave 1 2 3 4 5 6 7 8 9 0 minus equal"), (112, 934, "backspace"),
    (112, 1058, "insert home pageup"),
    (178, 66, "tab"), (178, 148, "q w e r t y u i o p lbracket rbracket"),
    (178, 956, "backslash"), (178, 1058, "delete end pagedown"),
    (244, 180, "a s d f g h j k l semicolon apostrophe"), (244, 940, "enter"),
    (310, 98, "shift"), (310, 212, "z x c v b n m comma period slash"),
    (310, 960, "shift"), (310, 1124, "up"),
    (376, 66, "ctrl"), (376, 262, "alt"), (376, 510, "space"),
    (376, 758, "alt"), (376, 956, "ctrl"), (376, 1058, "left down right"),
)
_CELLS = [(key, x + 66 * i, y) for y, x, keys in _ROWS for i, key in enumerate(keys.split())]
_MATCH = 0.78
_MARGIN = 0.08


@dataclass(frozen=True)
class Keyboard:
    title: np.ndarray
    faces: np.ndarray
    slot: int


def _panel(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 195, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    matches = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 590 or abs(w / h - 1240 / 458) > 0.05 or cv2.contourArea(contour) < 0.97 * w * h:
            continue
        top = y - round(80 * h / 458)
        if top >= 0:
            matches.append(image[top:y + h, x:x + w])
    if len(matches) != 1:
        raise ValueError("未找到唯一的完整键盘区域，请提供包含标题、预设编号和所有键位的设置页截图")
    return cv2.resize(matches[0], (1240, 538), interpolation=cv2.INTER_LINEAR)


def read_keyboard(path: Path) -> Keyboard:
    with path.open("rb") as stream:
        data = stream.read(32 * 1024 * 1024 + 1)
    if not data or len(data) > 32 * 1024 * 1024:
        raise ValueError("键位截图为空或超过 32 MiB")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("无法解码键位截图") from exc
    if image is None:
        raise ValueError("无法解码键位截图")
    board = _panel(image)
    # The selected PRESETS button has a green background, inactive buttons are gray.
    active = []
    for i, x in enumerate((982, 1022, 1062), start=1):
        button = board[26:48, x - 11:x + 11]
        if button[:, :, 1].mean() - button[:, :, 0].mean() > 40:
            active.append(i)
    if len(active) != 1:
        raise ValueError("无法确认当前预设编号，请检查截图是否完整、清晰")
    gray = cv2.GaussianBlur(cv2.cvtColor(board, cv2.COLOR_BGR2GRAY), (5, 5), 1.0)
    title = gray[15:61, 244:570]
    # Exclude the fixed physical key legend, retaining a margin for translation.
    faces = np.stack([gray[80+y+20:80+y+60, x-28:x+28] for _, x, y in _CELLS])
    if title.std() < 25:
        raise ValueError("快捷键设置标题不清晰")
    return Keyboard(title, faces, active[0])


def _similarity(template: np.ndarray, face: np.ndarray) -> float:
    crop = template[4:-4, 4:-4]
    if crop.std() < 8:
        return 0.0
    return float(cv2.matchTemplate(face, crop, cv2.TM_CCOEFF_NORMED).max())


def _empty(face: np.ndarray) -> bool:
    return bool(face[4:-4, 4:-4].mean() > 230)


def calibrate(image: Path, preset: Path, reference: Path) -> dict:
    """Keep the initial label templates independent of subsequent edits to current.yaml."""
    _, bindings = _read_key_preset(_read_text(preset), "maplestory_n")
    keyboard = read_keyboard(image)
    labels = []
    for action, key in bindings.items():
        if key is None:
            continue
        indices = [i for i, (name, _, _) in enumerate(_CELLS) if name == key]
        if (not indices or _empty(keyboard.faces[indices[0]])
                or _similarity(keyboard.faces[indices[0]], keyboard.faces[indices[0]]) < _MATCH):
            raise ValueError(f"基准图无法确认 {action} 所在的键 {key}，请先核对预设")
        labels.append((action, str(indices[0])))
    if not labels:
        raise ValueError("需要至少一个已核对的键位作为基准")
    reference.parent.mkdir(parents=True, exist_ok=True)
    with reference.open("xb") as output:
        np.savez_compressed(output, version=1, title=keyboard.title, faces=keyboard.faces,
                            slot=keyboard.slot, labels=np.array(labels))
    return {"status": "calibrated", "preset_slot": keyboard.slot, "label_count": len(labels)}


def _load_reference(path: Path) -> tuple[Keyboard, dict[str, int]]:
    try:
        with np.load(path, allow_pickle=False) as data:
            keyboard = Keyboard(data["title"], data["faces"], int(data["slot"]))
            labels = {str(name): int(idx) for name, idx in data["labels"]}
            if (int(data["version"]) != 1 or keyboard.title.shape != (46, 326)
                    or keyboard.faces.shape != (len(_CELLS), 40, 56)
                    or not labels or not all(0 <= i < len(_CELLS) for i in labels.values())):
                raise ValueError
    except (KeyError, ValueError, TypeError, EOFError, BadZipFile) as exc:
        raise ValueError("键位基准文件损坏或版本不匹配，请使用已核对的截图重新建立基准") from exc
    return keyboard, labels


def compare(image: Path, preset: Path, reference: Path) -> dict:
    """Match a known action only when its label has one unambiguous destination."""
    preset_id, bindings = _read_key_preset(_read_text(preset), "maplestory_n")
    baseline, labels = _load_reference(reference)
    keyboard = read_keyboard(image)
    if _similarity(baseline.title, keyboard.title) < 0.75:
        raise ValueError("设置页标题与基准不符，请检查界面语言或缩放")
    hits = defaultdict(list)
    changed_keys, occupied = set(), set()
    for i, (key, _, _) in enumerate(_CELLS):
        face, old = keyboard.faces[i], baseline.faces[i]
        if _empty(face):
            if not _empty(old):
                changed_keys.add(key)
            continue
        occupied.add(key)
        if _empty(old) or _similarity(old, face) < _MATCH:
            changed_keys.add(key)
        ranked = sorted(((_similarity(baseline.faces[idx], face), action)
                         for action, idx in labels.items()), reverse=True)
        score, action = ranked[0]
        if score >= _MATCH and (len(ranked) == 1 or score - ranked[1][0] >= _MARGIN):
            hits[action].append((key, score))

    changes, review, unchanged = [], [], []
    for action, old_key in bindings.items():
        if action not in labels:
            review.append({"action": action, "reason": "no_reference"})
            continue
        keys = {key for key, _ in hits[action]}
        if len(keys) != 1:
            reason = "ambiguous" if keys else "not_visible"
            review.append({"action": action, "reason": reason, "keys": sorted(keys)})
            continue
        key, score = max(hits[action], key=lambda item: item[1])
        if old_key == key:
            unchanged.append(action)
        else:
            changes.append({"action": action, "before": old_key, "after": key,
                            "similarity": round(score, 3)})
    # Keys without a known label may be icons, cursor occlusion or newly assigned.
    explained = {key for matches in hits.values() for key, _ in matches}
    unexplained = (changed_keys & occupied) - explained
    return {"preset_id": preset_id, "reference_slot": baseline.slot, "screenshot_slot": keyboard.slot,
            "slot_changed": baseline.slot != keyboard.slot, "changes": changes, "unchanged": unchanged,
            "review": review, "visual_changes": sorted(changed_keys),
            "unidentified_keys": sorted(unexplained), "preset_written": False}


def format_changes(result: dict) -> str:
    names = {
        "move_left": "向左移动", "move_right": "向右移动", "jump": "跳跃", "basic_attack": "攻击",
        "primary_skill": "主要技能", "pickup": "拾取", "sit": "坐下", "interact": "NPC/采集",
        "character_info": "角色信息", "equipment": "装备", "inventory": "道具", "quests": "任务",
        "skills": "技能", "world_map": "世界地图", "minimap": "小地图", "party": "队伍",
        "friends": "好友", "settings": "设置", "guide": "向导", "menu": "菜单", "system_settings": "系统设置",
    }
    lines = [f"截图预设 {result['screenshot_slot']} · 匹配 {len(result['unchanged'])} 项"
             f" · 疑似改键 {len(result['changes'])} 项"]
    if result["slot_changed"]:
        lines.append(f"截图与基准预设 {result['reference_slot']} 不同，先确认是否切换了预设。")
    for change in result["changes"]:
        action = change["action"]
        lines.append(f"  {names.get(action, action)}  {change['before'] or '未知'} → {change['after']}")
    for reason, message in (("not_visible", "未找到清晰标签"), ("ambiguous", "多个键匹配"),
                            ("no_reference", "尚无参考标签")):
        actions = [names.get(r["action"], r["action"]) for r in result["review"] if r["reason"] == reason]
        if actions:
            lines.append(message + "  " + "、".join(actions))
    if result["unidentified_keys"]:
        lines.append("图标变化或遮挡待核对  " + "、".join(result["unidentified_keys"]))
    lines.append("仅比对截图，未修改当前键位。")
    return "\n".join(lines)
