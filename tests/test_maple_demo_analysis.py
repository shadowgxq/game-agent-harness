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
    assert demo.features(scene())["exp"] == 80
    assert demo.outcome(demo.features(double), demo.features(scene()))["dx"] is None
    with pytest.raises(ValueError):
        demo.features(scene()[:770, :900])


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
