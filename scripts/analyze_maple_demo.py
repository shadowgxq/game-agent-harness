"""Build a local, review-only skill library from one run split into foreground segments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import tempfile
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from game_agent_harness.maple_experience import read_experience
from game_agent_harness.maple_markers import minimap_marker

DIRECTIONS = {"move_left": "left", "move_right": "right", "platform_down": "down"}
ARROWS = {"left": "向左", "right": "向右", "down": "向下", "free": "无方向", "mixed": "多方向"}
# Offline grouping heuristics. These do not set any executor timings.
BURST_MS = 350
FOLLOW_MS = 800
LOW_MP = 0.18


def direction(event):
    held = [DIRECTIONS[k] for k in event["held"] if k in DIRECTIONS]
    return "mixed" if len(held) > 1 else next(iter(held), "free")


def group_actions(events):
    """Partition one session. A follow-up is a relation, never another training row."""
    groups = []
    for i, e in enumerate(events):
        if (
            i
            and e["action"] == events[i - 1]["action"] == "jump"
            and direction(e) == direction(events[i - 1])
            and 0 < e["down_ms"] - events[i - 1]["down_ms"] <= BURST_MS
        ):
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def classify(events, group):
    e = events[group[0]]
    name, d = e["action"], direction(e)
    if name == "jump":
        if d == "down":
            return "drop_attempt", "下方向配合跳跃"
        key = "jump_series" if len(group) > 1 else "jump_once"
        return f"{key}_{d}", ARROWS[d] + ("连续跳跃" if len(group) > 1 else "单次跳跃")
    if name == "primary_skill" and d in ("left", "right"):
        return "attack_" + d, ARROWS[d] + "主攻"
    if name in DIRECTIONS:
        return name, ARROWS[DIRECTIONS[name]] + "方向键"
    return name, e["description"]


def follow(events, group):
    i = group[-1]
    if events[i]["action"] == "jump" and i + 1 < len(events):
        nxt = events[i + 1]
        if (
            nxt["action"] in ("primary_skill", "wings")
            and 0 < nxt["down_ms"] - events[i]["down_ms"] <= FOLLOW_MS
        ):
            return nxt["action"]
    return None


def features(im):
    """This recording uses the compact, titleless minimap at 1024x768."""
    if im is None or im.shape != (768, 1024, 3):
        raise ValueError("需要 1024×768 冒险岛 N 客户区画面")
    xy = minimap_marker(im[31:119, 19:192], left=19, top=31)
    # Top edge of the mana bar avoids the numerical overlay.
    line = im[733, 441:608].astype(int)
    mp = int(np.count_nonzero(line[:, 0] - line[:, 2] > 70))
    exp, _ = read_experience(im[760:]) or (None, None)
    valid = np.mean(np.abs(im[732, 445:604].astype(int) - [80, 73, 75]) < 12) > 0.95
    return {"xy": xy, "mp": mp if valid else None, "exp": exp}


def signature(im):
    # Exclude HUD, names in the chat area and the progress bar from similarity.
    return cv2.resize(
        cv2.cvtColor(im[130:600, 80:935], cv2.COLOR_BGR2GRAY), (32, 20), interpolation=cv2.INTER_AREA
    ).astype(np.int16)


def similar(a, b):
    return (
        abs(a["xy"][0] - b["xy"][0]) <= 7
        and abs(a["xy"][1] - b["xy"][1]) <= 4
        and np.abs(a["sig"] - b["sig"]).mean() <= 18
    )


def pick(rows):
    """Select first occurrences in recording order, without considering the result."""
    kept = defaultdict(list)
    hashes = {}
    for row in rows:
        if row["filter"]:
            continue
        if row["hash"] in hashes:
            row["filter"], row["duplicate"] = "same_frame", hashes[row["hash"]]
            continue
        prior = kept[row["skill"]]
        match = next((p for p in prior if similar(row, p)), None)
        if match:
            row["filter"], row["duplicate"] = "similar", match["id"]
            continue
        row["filter"] = "selected"
        hashes[row["hash"]] = row["id"]
        prior.append(row)


def frame_data(root, source):
    path, expected = source
    file = (root / path).resolve()
    if not file.is_relative_to(root):
        raise ValueError("画面路径越界")
    buf = file.read_bytes()
    if expected and hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("操作前画面校验失败 " + path)
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return path, (features(im), signature(im) if expected else None)


def delta(a, b):
    return b - a if a is not None and b is not None else None


def outcome(before, after):
    xy, end = before["xy"], after.get("xy")
    dx, dy = (end[0] - xy[0], end[1] - xy[1]) if xy and end else (None, None)
    return {
        "dx": dx,
        "dy": dy,
        "mp_delta": delta(before["mp"], after.get("mp")),
        "exp_delta": delta(before["exp"], after.get("exp")),
    }


def analyze_segment(root, session):
    if not re.fullmatch(r"demo_[0-9a-f]{16}", session):
        raise ValueError("无效录制编号")
    with (root / (session + ".events.jsonl")).open(encoding="utf8") as f:
        header, *events = [json.loads(line) for line in f]
    if (
        header["session"] != session
        or not events
        or Counter(e["action"] for e in events) != header["counts"]
        or any(a["down_ms"] > b["down_ms"] for a, b in itertools.pairwise(events))
    ):
        raise ValueError("动作索引不完整 " + session)
    with (root / (session + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        source = {r["frame_ref"]: r for r in csv.DictReader(f)}
    if any(r["session_id"] != session for r in source.values()):
        raise ValueError("审核表和录制编号不一致")
    times = sorted(int(p.stem) for p in (root / "visual" / session).glob("*.png"))
    if not times:
        raise ValueError("缺少配套的连续帧 visual/" + session)
    files = [(k, r["frame_sha256"]) for k, r in source.items()]
    files.extend((f"visual/{session}/{t}.png", None) for t in times)
    with ThreadPoolExecutor(max_workers=5) as pool:
        data = dict(pool.map(lambda x: frame_data(root, x), files))

    def at(t):
        i = bisect_left(times, t)
        if i < len(times) and times[i] <= t + 300:
            return f"visual/{session}/{times[i]}.png", times[i]
        return None, None

    groups = group_actions(events)
    rows = []
    for group in groups:
        first, last = group[0], group[-1]
        item = events[first]
        skill, label = classify(events, group)
        next_action = follow(events, group)
        start = item["down_ms"]
        ref = item["frame_ref"]
        before, sig = data.get(ref, ({"xy": None, "mp": None, "exp": None}, None))
        entry = source.get(ref)
        if ref and (not entry or not 0 <= start - int(entry["captured_mono_ms"]) <= 150):
            raise ValueError("操作前画面时间不匹配 " + ref)
        # Outcome belongs to a window, not to a presumed hit or a completed jump.
        anchor = events[last]["down_ms"]
        after, stamp = at(anchor + 300)
        review, late = at(anchor + 900)
        later = data[review][0] if review else {}
        current = data[after][0] if after else {}
        extra = [e["action"] for e in events[last + 1 :] if late and e["down_ms"] <= late]
        issue = ""
        if not entry:
            issue = "no_frame"
        elif (
            entry["is_risk_or_sensitive"].lower() not in ("", "false", "0", "no")
            or entry["review_status"] != "pending"
            or entry["candidate_review_status"] != "pending"
        ):
            issue = "reviewed_or_flagged"
        elif any(events[i]["up_ms"] is None for i in group):
            issue = "unfinished"
        elif not before["xy"] or before["mp"] is None:
            issue = "uncertain_hud"
        elif before["mp"] < 167 * LOW_MP:
            issue = "low_mp"
        elif direction(item) == "mixed" or "chat_open" == item["action"]:
            issue = "ambiguous"
        identifier = entry["id"] if entry else f"{session}_missing_{first + 1}"
        rows.append(
            {
                "id": identifier,
                "session": session,
                "first": first + 1,
                "last": last + 1,
                "action": item["action"],
                "held": item["held"],
                "repeats": len(group),
                "skill": skill,
                "label": label,
                "follow": next_action,
                "start_ms": start,
                "before": ref,
                "after": after,
                "late": review,
                "after_ms": delta(start, stamp),
                "late_ms": delta(start, late),
                "extra": extra,
                "xy": before["xy"],
                "mp": before["mp"],
                "exp": before["exp"],
                "early": outcome(before, current),
                "effect": outcome(before, later),
                "filter": issue,
                "duplicate": None,
                "sig": sig,
                "source": entry,
                "hash": entry["frame_sha256"] if entry else None,
            }
        )
    all_hud = [data[f"visual/{session}/{t}.png"][0] for t in times]
    info = {
        "session": session,
        "span_ms": times[-1] - times[0],
        "visual_frames": len(times),
        "counts": header["counts"],
        "actions": len(events),
        "groups": len(rows),
        "mp_low_frames": sum(h["mp"] is not None and h["mp"] < 167 * LOW_MP for h in all_hud),
        "first_hud": all_hud[0],
        "last_hud": all_hud[-1],
        "reason": header["reason"],
        "preset": header["preset"],
        "knowledge": header["knowledge_sha256"],
    }
    return rows, info


def evidence(items):
    def measure(field, predicate):
        values = [r["effect"][field] for r in items if r["effect"][field] is not None]
        return {
            "observed": len(values),
            "matching": sum(predicate(v) for v in values),
            ("median_exp" if field == "exp_delta" else "median_px"): median(values) if values else None,
        }

    return {
        "windows": len(items),
        "overlapping": sum(bool(r["extra"]) for r in items),
        "left": measure("dx", lambda v: v <= -2),
        "right": measure("dx", lambda v: v >= 2),
        "down": measure("dy", lambda v: v >= 2),
        "up": measure("dy", lambda v: v <= -2),
        "mp_decrease": measure("mp_delta", lambda v: v <= -2),
        "exp_increase": measure("exp_delta", lambda v: v > 0),
    }


def library(rows):
    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[r["skill"]].append((r, r))
        if r["follow"]:
            nxt = rows[i + 1]
            assert r["session"] == nxt["session"] and nxt["first"] == r["last"] + 1
            buckets[r["skill"] + "_then_" + r["follow"]].append((r, nxt))
    skills = {}
    for name, pairs in buckets.items():
        first, end = pairs[0]
        combo = first is not end
        pattern = [first["action"]] + ([end["action"]] if combo else [])
        label = first["label"] + (
            " → " + ("主攻" if end["action"] == "primary_skill" else "高跳") if combo else ""
        )
        if end["action"] in ("primary_skill", "siege_bomber", "scurvy_summons", "recoil_shot"):
            review = "对照技能动画、目标反应和资源变化，单独确认是否命中"
        elif end["action"] == "wings" or first["action"] == "jump":
            review = "核对小地图纵向变化和实际落脚平台，区分跳起和落地"
        else:
            review = "核对方向、实际位移和平台边缘"
        skills[name] = {
            "name": label,
            "pattern": pattern,
            "review": review,
            "examples": len(pairs),
            "status": "sparse" if len(pairs) < 3 else "draft",
            "segments": len({a["session"] for a, b in pairs}),
            "opening_held": Counter(" + ".join(a["held"]) or "none" for a, b in pairs),
            "first_action_repeats": Counter(a["repeats"] for a, b in pairs),
            "final_action_windows": evidence([b for a, b in pairs]),
            "references": [[a["id"], b["id"]] if combo else [a["id"]] for a, b in pairs],
        }
    return skills


def write_csv(path, items):
    if not items:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def write_review(dest, root, summary, timeline):
    rel = Path(os.path.relpath(root, dest)).as_posix() + "/"
    template = Path(__file__).with_name("maple_demo_review.html").read_text(encoding="utf8")
    payload = json.dumps({"root": rel, "summary": summary, "rows": timeline}, ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    (dest / "index.html").write_text(template.replace("/*DATA*/", payload), encoding="utf8")


def keyboard_window(row, events, start, end):
    """Keep the whole chord and intervening keys separate from the input frame."""
    first, last = row["first"] - 1, row["last"]
    group = events[first:last]
    source = row["source"]
    if (len(group) != row["repeats"] or group[0]["frame_ref"] != row["before"]
            or group[0]["down_ms"] != int(source["decision_mono_ms"])):
        return None
    bindings = {c["id"]: c["args"].get("key") for c in json.loads(source["candidates_json"])}
    if any(e["action"] != row["action"] or e["up_ms"] is None
           or not start <= e["down_ms"] < e["up_ms"] <= end for e in group):
        return None
    held = {e["action"] for e in events[:first] if (e["up_ms"] or end + 1) > group[0]["down_ms"]}
    if held != set(group[0]["held"]):
        return None
    keys, context = [], []
    for i, e in enumerate(events):
        if e["down_ms"] > end or (e["up_ms"] is not None and e["up_ms"] <= start):
            continue
        if (not e.get("key") or e["key"].startswith("mouse_") or e["key"] != bindings.get(e["action"])
                or e["up_ms"] is None or e["up_ms"] <= e["down_ms"]
                or e["duration_ms"] != e["up_ms"] - e["down_ms"]):
            return None
        target = keys if first <= i < last else context
        target.append({k: e[k] for k in ("action", "key", "down_ms", "up_ms", "duration_ms", "held")})
    return dict(keys=keys, context_keys=context, captured_mono_ms=start)


def keyboard_subset(rows, events, per_action):
    """Take separate windows with complete key edges. Never rank by outcome."""
    actions = ("platform_down", "primary_skill", "move_left", "move_right", "jump", "wings")
    chosen = {}
    windows = defaultdict(list)
    for action in actions:
        count = 0
        for row in rows:
            if row["action"] != action or row["filter"] != "selected":
                continue
            if any(None in row[k].values() for k in ("early", "effect")):
                continue
            source = row["source"]
            start = int(source["captured_mono_ms"])
            end = row["start_ms"] + row["late_ms"]
            session = row["session"]
            if any(start <= b and end >= a for a, b in windows[session]):
                continue
            window = keyboard_window(row, events[session], start, end)
            if not window:
                continue
            chosen[row["id"]] = window
            windows[session].append((start, end))
            count += 1
            if count == per_action:
                break
        if count < per_action:
            raise ValueError(f"{action} 只有 {count} 个符合条件的独立片段")
    return [dict(row, **chosen[row["id"]]) for row in rows if row["id"] in chosen]


def export_keyboard(results, sessions, root, dest, per_action):
    if per_action < 1 or len({(s["preset"], s["knowledge"]) for s in sessions}) != 1:
        raise ValueError("需要相同预设、知识版本和正数样本配额")
    if dest.exists():
        raise FileExistsError(dest)
    events = {}
    for session in sessions:
        name = session["session"]
        with (root / (name + ".events.jsonl")).open(encoding="utf8") as f:
            next(f)
            events[name] = [json.loads(line) for line in f]
    pick(results)
    rows = keyboard_subset(results, events, per_action)
    group = "farm_" + sessions[0]["session"]
    timeline, drafts = [], []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging) / "review"
        folder.mkdir()
        for row in rows:
            entry = dict(row["source"], source_group_id=group, choice="")
            item = {k: v for k, v in row.items() if k not in ("sig", "source", "hash")}
            for field in ("before", "after", "late"):
                ref = row[field]
                path = (root / ref).resolve()
                if not path.is_relative_to(root) or Path(ref).is_absolute() or ".." in Path(ref).parts:
                    raise ValueError("画面路径越界")
                target = folder / ref
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
                if field == "before" and digest != row["hash"]:
                    raise ValueError("操作前画面校验失败 " + ref)
                item[field + "_sha256"] = digest
            timeline.append(item)
            drafts.append(entry)
        write_csv(folder / "review_candidates.csv", drafts)
        write_csv(folder / "evidence.csv", [
            {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple, dict)) else v
             for k, v in r.items()} for r in timeline
        ])
        summary = dict(actions=sum(r["repeats"] for r in rows), selection={"selected": len(rows)},
                       source_group_id=group, review_only=True, executable=False,
                       counts=Counter(r["action"] for r in rows))
        (folder / "keyboard.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in timeline), encoding="utf8")
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        write_review(folder, folder, summary, timeline)
        folder.rename(dest)
    print(json.dumps(summary, ensure_ascii=False))


def save(results, sessions, root, dest):
    if len({(s["preset"], s["knowledge"]) for s in sessions}) != 1:
        raise ValueError("检测到不同预设或知识版本，应分开分析")
    dest.mkdir(parents=True, exist_ok=False)
    pick(results)
    skills = library(results)
    selected = [r for r in results if r["filter"] == "selected"]
    source_group = "farm_" + sessions[0]["session"]
    # Keep the existing single-action schema. Compound names have no candidate
    # snapshot at capture time, so they stay in the separate review library.
    drafts = [
        dict(
            r["source"],
            source_group_id=source_group,
            choice="",
            review_status="pending",
            candidate_review_status="pending",
        )
        for r in selected
    ]
    write_csv(dest / "review_candidates.csv", drafts)
    timeline = [{k: v for k, v in r.items() if k not in ("sig", "source", "hash")} for r in results]
    write_csv(
        dest / "evidence.csv",
        [
            {
                **{k: v for k, v in r.items() if k not in ("early", "effect")},
                **{"early_" + k: v for k, v in r["early"].items()},
                **r["effect"],
            }
            for r in timeline
        ],
    )
    counts = Counter(r["filter"] for r in results)
    attacks = [r for r in results if r["action"] == "primary_skill"]
    solo = [r for r in attacks if r["late"] and not r["extra"] and not r["held"]]
    jumps = [r for r in results if r["skill"] in ("jump_series_left", "jump_series_right")]
    meta = {
        "schema": "maple_demo_patterns_v1",
        "review_only": True,
        "executable": False,
        "source_group_id": source_group,
        "sessions": sessions,
        "groups": len(results),
        "selection": counts,
        "actions": sum(s["actions"] for s in sessions),
        "duration_ms": sum(s["span_ms"] for s in sessions),
        "visual_frames": sum(s["visual_frames"] for s in sessions),
        "rules": {
            "burst_ms": BURST_MS,
            "follow_ms": FOLLOW_MS,
            "min_mp": LOW_MP,
            "motion_threshold_px": 2,
            "mp_threshold_px": 2,
            "exp_unit": "visible_total",
        },
        "jump_series": len(jumps),
        "jump_follow": Counter(r["follow"] or "other" for r in jumps),
        "primary": evidence(attacks),
        "primary_without_other_inputs": evidence(solo),
        "templates": skills,
    }
    (dest / "skill_library.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    summary = {k: v for k, v in meta.items() if k not in ("templates", "sessions")}
    write_review(dest, root, summary, timeline)
    main = meta["primary"]
    left = evidence([r for r in jumps if r["skill"] == "jump_series_left"])["left"]
    right = evidence([r for r in jumps if r["skill"] == "jump_series_right"])["right"]
    observed = left["observed"] + right["observed"]
    matched = left["matching"] + right["matching"]
    drop = evidence([r for r in results if r["skill"] == "drop_attempt"])["down"]
    sparse = sum(t["status"] == "sparse" for t in skills.values())
    lines = [
        "# 当前地图示教复盘",
        "",
        f"{len(sessions)} 段前台录制，共 {meta['duration_ms'] / 1000:.1f} 秒。{meta['actions']} 次按下合并为 {len(results)} 个动作片段，保留 {len(selected)} 个待审候选。",
        "",
        "[逐条查看前后画面](index.html) · [技能库草稿](skill_library.json) · [待审候选](review_candidates.csv) · [全部片段证据](evidence.csv)",
        "",
        "## 动作习惯",
        "",
        f"左右连跳 {len(jumps)} 组，其中 {meta['jump_follow'].get('primary_skill', 0)} 组后接主攻，{meta['jump_follow'].get('wings', 0)} 组后接高跳。跳跃按下次数不等于游戏内实际起跳次数。",
        "",
        f"小地图可比较的左右连跳有 {observed} 组，其中 {matched} 组向按键方向移动至少 2 像素。下方向配合跳跃中有 {drop['matching']}/{drop['observed']} 组可见下降至少 2 像素。这些是位移线索，落点仍需人工确认。",
        "",
        f"主攻共 {len(attacks)} 次，{main['mp_decrease']['matching']} 个窗口内蓝条缩短至少 2 像素，{main['exp_increase']['matching']} 个窗口内可见经验数字增长。{main['overlapping']} 个窗口有后续按键，召唤物也可能产生收益。不能据此计算命中率。",
        "",
        f"共 {len(skills)} 个模板，其中 {sparse} 个少于 3 例。低蓝片段 {counts['low_mp']} 个，未纳入常规动作候选。保留全部记录用于复盘。",
        "",
        "| 模板 | 出现次数 | 有位移读数 | 蓝条缩短 | 经验条增长 |",
        "|---|---:|---:|---:|---:|",
    ]
    for value in skills.values():
        ev = value["final_action_windows"]
        lines.append(
            f"| {value['name']} | {value['examples']} | {ev['left']['observed']} | {ev['mp_decrease']['matching']} | {ev['exp_increase']['matching']} |"
        )
    lines.extend(
        [
            "",
            "## 口径与限制",
            "",
            "- 同方向、相邻按下间隔不超过 350 毫秒的跳跃归成一组。组末 800 毫秒内直接按主攻或高跳时另记组合，同一示范可出现在基础和组合模板中。少于 3 例的模板标记为稀少。",
            "- 每组从首按前的画面开始，取末次按下后 300 和 900 毫秒起各 300 毫秒内的第一帧。表格汇总第二个窗口，组合按最后一个动作的窗口统计。小地图向右、向下为正，坐标缺失时不推算。",
            "- 筛选仅用操作前画面和示教，不按后续收益筛选。排除未松键、界面读数不清和低蓝等情况。同类动作的小地图位置相差不超过横向 7、纵向 4 像素，且游戏区域缩至 32×20 后灰度平均绝对差不超过 18 时只保留首例。原图不删除。",
            "- 待审表保留原按键级候选，答案留空。组合模板仅供复核，未经验证不能接入执行器。本次各段属于同一轮，统一来源组。导入时图片根目录使用原录制目录，仅操作前画面可作输入。需另行审核敏感内容、候选与答案。",
            "",
            "筛选统计 " + "、".join(f"{k} {v}" for k, v in counts.items()),
        ]
    )
    (dest / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/work"))
    parser.add_argument("--out", type=Path, required=True, help="指定新的输出目录，已有目录不会被覆盖")
    parser.add_argument("--keyboard-per-action", type=int, help="每类按键导出指定数量的独立片段，包含前后画面和按键时序")
    parser.add_argument("sessions", nargs="+", help="同一轮录制按先后顺序列出示教编号")
    args = parser.parse_args()
    if len(set(args.sessions)) != len(args.sessions):
        parser.error("重复的录制编号")
    results, sessions = [], []
    for name in args.sessions:
        rows, info = analyze_segment(args.root.resolve(), name)
        results.extend(rows)
        sessions.append(info)
    if args.keyboard_per_action is not None:
        export_keyboard(results, sessions, args.root.resolve(), args.out.resolve(), args.keyboard_per_action)
    else:
        save(results, sessions, args.root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
