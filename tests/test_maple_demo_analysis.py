import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import analyze_maple_demo as demo


def event(t, action="jump", held=("move_left",)):
    return {"action": action, "down_ms": t, "up_ms": t + 80, "held": list(held), "description": action}


def test_burst_and_follow_respect_direction_order_and_time():
    events = [
        event(0),
        event(350),
        event(400, held=("move_right",)),
        event(800, held=("move_right",)),
        event(950, "primary_skill"),
        event(1200),
        event(2001, "wings"),
    ]
    groups = demo.group_actions(events)
    assert groups == [[0, 1], [2], [3], [4], [5], [6]]
    assert demo.classify(events, groups[0])[0] == "jump_series_left"
    assert demo.follow(events, [3]) == "primary_skill"
    assert demo.follow(events, [5]) is None
    assert demo.follow(events, [0, 1]) is None
    assert demo.follow(events[:4], [3]) is None
    assert demo.classify([event(1, held=["platform_down"])], [0])[0] == "drop_attempt"


def test_dedup_uses_decision_image_and_action_only():
    def row(i, x=0, skill="jump", issue=""):
        return {
            "id": i,
            "hash": str(i),
            "skill": skill,
            "xy": (x, 0),
            "sig": np.zeros((2, 3)),
            "filter": issue,
        }

    rows = [row(0, issue="low_mp"), row(1), row(2, x=3), row(3, x=9), row(4, skill="wings"), row(5)]
    rows[2]["follow"] = "wings"
    rows[5]["hash"] = rows[1]["hash"]
    demo.pick(rows)
    assert [r["filter"] for r in rows] == [
        "low_mp",
        "selected",
        "similar",
        "selected",
        "selected",
        "same_frame",
    ]
    assert rows[2]["duplicate"] == 1


def scene(x=60):
    im = np.zeros((768, 1024, 3), np.uint8)
    im[732, 445:604] = [80, 73, 75]
    im[733, 441:590] = [245, 220, 46]
    im[760:, 5:80] = [20, 202, 230]
    im[49:55, x : x + 6] = [34, 238, 255]
    im[49:51, x : x + 6] = 0
    im[49:51, x + 2 : x + 4] = [34, 238, 255]
    im[54, x : x + 4] = 0
    return im


def test_no_location_guess_if_multiple_dots_or_bad_layout():
    double = np.maximum(scene(), scene(110))
    assert demo.features(double)["xy"] is None
    assert demo.features(scene())["xy"] == (63, 52)
    assert demo.features(scene())["exp"] is None
    assert demo.outcome(demo.features(double), demo.features(scene()))["dx"] is None
    with pytest.raises(ValueError):
        demo.features(scene()[:770, :900])


def test_keyboard_window_requires_complete_matching_chord():
    row = dict(first=2, last=2, before="jump.png", action="jump", repeats=1,
               source=dict(decision_mono_ms="1000", candidates_json=json.dumps([
                   dict(id="jump", args=dict(key="space")), dict(id="move_left", args=dict(key="left")),
               ])))
    left = dict(action="move_left", key="left", down_ms=850, up_ms=1050, duration_ms=200, held=[])
    jump = dict(event(1000), key="space", duration_ms=80, frame_ref="jump.png")
    window = demo.keyboard_window(row, [left, jump], 990, 1900)
    assert window["keys"][0]["key"] == "space" and window["context_keys"] == [left]
    for invalid in [dict(up_ms=None), dict(duration_ms=50), dict(key="a"), dict(frame_ref="other.png")]:
        assert demo.keyboard_window(row, [left, dict(jump, **invalid)], 990, 1900) is None
    assert demo.keyboard_window(row, [dict(left, up_ms=900, duration_ms=50), jump], 990, 1900) is None


def test_balanced_keyboard_export_is_self_contained_and_pending(tmp_path):
    session = "demo_0123456789abcdef"
    bindings = dict(jump="space", move_left="left", move_right="right", primary_skill="a",
                    platform_down="down", wings="w")
    candidates = json.dumps([dict(id=a, args=dict(key=k)) for a, k in bindings.items()])
    events, rows = [], []
    for i, (action, key) in enumerate(bindings.items(), 1):
        t = 2000 * i
        before = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / before), scene(i * 10))
        digest = hashlib.sha256((tmp_path / before).read_bytes()).hexdigest()
        events.append(dict(event(t, action, ()), key=key, duration_ms=80, frame_ref=before))
        source = dict(frame_ref=before, captured_mono_ms=t-20, decision_mono_ms=t, choice=action,
                      review_status="pending", candidate_review_status="pending", candidates_json=candidates)
        rows.append(dict(id=str(i), session=session, source=source, hash=digest, first=i, last=i,
                         action=action, skill=action, repeats=1, start_ms=t, late_ms=900, filter="",
                         early={"dx": 2}, effect={"dx": 3}, before=before, after="early.png", late="late.png"))
    for name in ("early.png", "late.png"):
        assert cv2.imwrite(str(tmp_path / name), scene())
    (tmp_path / f"{session}.events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [{}, *events]), encoding="utf8")
    sessions = [dict(session=session, knowledge="test", preset="p")]
    dest = tmp_path / "bundle"
    demo.export_keyboard(rows, sessions, tmp_path, dest, 1)
    data = [json.loads(line) for line in (dest / "keyboard.jsonl").read_text(encoding="utf8").splitlines()]
    assert {item["action"] for item in data} == set(bindings)
    for item in data:
        for field in ("before", "after", "late"):
            assert hashlib.sha256((dest / item[field]).read_bytes()).hexdigest() == item[field + "_sha256"]
    with (dest / "review_candidates.csv").open(encoding="utf-8-sig") as f:
        drafts = list(csv.DictReader(f))
    assert len(drafts) == 6 and all(not r["choice"] and "keys" not in r for r in drafts)
    with pytest.raises(FileExistsError):
        demo.export_keyboard(rows, sessions, tmp_path, dest, 1)
    with pytest.raises(ValueError, match="独立片段"):
        demo.export_keyboard(rows, sessions, tmp_path, tmp_path / "short", 2)
    assert not (tmp_path / "short").exists()


def test_review_is_offline_and_pending(tmp_path: Path):
    s = "demo_0123456789abcdef"
    visual = tmp_path / "visual" / s
    visual.mkdir(parents=True)
    for t in [1300, 1900]:
        assert cv2.imwrite(str(visual / f"{t}.png"), scene(42))
    before = tmp_path / "before.png"
    assert cv2.imwrite(str(before), scene())
    entry = {
        "session_id": s,
        "frame_ref": "before.png",
        "captured_mono_ms": "990",
        "frame_sha256": hashlib.sha256(before.read_bytes()).hexdigest(),
        "id": "x",
        "review_status": "pending",
        "candidate_review_status": "pending",
        "is_risk_or_sensitive": "",
        "choice": "jump",
    }
    demo.write_csv(tmp_path / (s + ".csv"), [entry])
    head = {
        "session": s,
        "counts": {"jump": 1},
        "preset": "p",
        "knowledge_sha256": "same",
        "reason": "time_limit",
    }
    e = dict(event(1000), frame_ref="before.png")
    (tmp_path / (s + ".events.jsonl")).write_text(json.dumps(head) + "\n" + json.dumps(e))
    rows, info = demo.analyze_segment(tmp_path.resolve(), s)
    assert rows[0]["effect"]["dx"] == -18
    assert rows[0]["after_ms"] == 300 and rows[0]["late_ms"] == 900
    out = tmp_path / "results"
    demo.save(rows, [info], tmp_path, out)
    with (out / "review_candidates.csv").open(encoding="utf-8-sig") as f:
        [candidate] = list(csv.DictReader(f))
    assert candidate["choice"] == "" and candidate["review_status"] == "pending"
    assert "late" not in candidate and candidate["frame_ref"] == "before.png"
    assert not json.loads((out / "skill_library.json").read_text(encoding="utf8"))["executable"]
    with pytest.raises(FileExistsError):
        demo.save(rows, [info], tmp_path, out)
    before.write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验失败"):
        demo.analyze_segment(tmp_path.resolve(), s)
