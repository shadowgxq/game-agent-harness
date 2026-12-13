"""Review only released, post-action evidence from the current agent report format."""

import json
from pathlib import Path

from .agent_context import aggregate


def read_report(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("task"), str)
        or not isinstance(data.get("events"), list)
        or not data.get("profile_version")
        or not all(isinstance(event, dict) for event in data["events"])
    ):
        raise ValueError("需要包含任务 ID、预设版本和事件的 Agent 报告")
    return data


def feedback_hint(reports):
    seen, results = set(), []
    for report in reversed(reports):
        if not report.get("released") or not report.get("live_input"):
            continue
        rows = []
        for event in report["events"]:
            key = report["task"], event.get("id")
            if (
                event.get("kind") != "feedback"
                or key in seen
                or not event.get("accepted")
                or not event.get("origin")
                or not event.get("frame")
                or event["origin"] == event["frame"]
            ):
                continue
            if not {"action", "confirmed", "before", "after"} <= event.keys():
                raise ValueError("任务反馈不完整")
            seen.add(key)
            rows.append(event)
        if rows:
            results.append(dict(task=report["task"], preset=report["profile_version"], **aggregate(rows)))
    return {"tasks": results, "note": "仅统计已释放且有前后帧的输入。未知效果不能证明键位错误。"}
