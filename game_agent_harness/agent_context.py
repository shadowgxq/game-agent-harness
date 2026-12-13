"""Projections for model requests. Full observations and event rows stay in the local log."""

from __future__ import annotations

from .agent_store import encode, terms

HUD_FIELDS = ("hp", "mp", "level_estimate", "exp_bar", "tracker")


def hud(state, fields=HUD_FIELDS):
    return {key: state[key] for key in fields if key in HUD_FIELDS and key in state}


def observation(state):
    """Limit cloud evidence to the HUD, local enumerations and an explicit visual question."""
    result = hud(state)
    for key in ("visible_slots", "signals", "available_actions"):
        if key in state:
            result[key] = list(state[key])
    if "inspection" in state:
        inspection = state["inspection"]
        result["inspection"] = {k: inspection[k] for k in ("question", "answer") if k in inspection}
    return result


def changes(event, fields=HUD_FIELDS):
    before, after = event["before"], event["after"]
    return {
        k: [before.get(k), after.get(k)] for k in fields if k in HUD_FIELDS and before.get(k) != after.get(k)
    }


def evidence(event):
    """One observation per distinct outcome. Keep the local event number for audit."""
    result = dict(action=event["action"], effect=event.get("effect", "unknown"), confirmed=event["confirmed"])
    if "id" in event:
        result["event"] = event["id"]
    if "duration_ms" in event:
        result["duration_ms"] = event["duration_ms"]
    if diff := changes(event):
        result["changes"] = diff
    if event.get("motion"):
        result["motion"] = {
            k: v for k, v in event["motion"].items()
            if k in ("terrain_dx", "minimap_dx", "source", "distance_px", "stop_reason")
        }
    return result


def outcome(event, fields=HUD_FIELDS):
    """Separate opposing resource changes without making every numeric value a new outcome."""
    trends = {}
    for field, (before, after) in changes(event, fields).items():
        if isinstance(before, (float, int)) and isinstance(after, (float, int)):
            trends[field] = "up" if after > before else "down"
    return (event.get("effect", "unknown"), event["confirmed"], tuple(sorted(trends.items())))


def aggregate(rows):
    stats, examples = {}, {}
    transitions = {}
    prior_action = None
    first = last = None
    for event in rows:
        if event["kind"] != "feedback":
            continue
        if first is None:
            first = event["before"]
        last = event["after"]
        name = event["action"]
        if name != "wait":
            if prior_action and prior_action != name:
                pair = (prior_action, name)
                transitions[pair] = transitions.get(pair, 0) + 1
            prior_action = name
        counts = stats.setdefault(name, {"attempts": 0, "accepted": 0, "confirmed": 0, "unknown": 0})
        counts["attempts"] += 1
        counts["accepted"] += int(event["accepted"])
        counts["confirmed" if event["confirmed"] else "unknown"] += 1
        if name == "wait" and event["before"] == event["after"]:
            continue
        item = evidence(event)
        examples[name, outcome(event)] = item
    result = dict(actions=stats, evidence=list(examples.values()), uncertain_attribution=True)
    if transitions:
        result["transitions"] = [[a, b, n] for (a, b), n in transitions.items()]
    if first is not None:
        result["first"] = hud(first)
        result["last"] = hud(last)
    return result


def milestones(rows):
    """Collapse renewals and repeated reports without copying screenshots or nested history."""
    groups = {}
    for event in rows:
        kind = event["kind"]
        if kind == "plan" and event["change"] != "keep":
            item = dict(objective=event["objective"], success=event["success"], reason=event["reason"])
        elif kind in ("help", "additional_evidence"):
            observed = observation(event["observed"])
            item = dict(reason=event.get("reason", "additional_evidence"))
            for key in ("signals", "inspection"):
                if key in observed:
                    item[key] = observed[key]
        elif kind == "gap":
            item = dict(topic=event["topic"], reason=event["reason"])
        elif kind == "research" and event["status"] != "queued":
            item = dict(topic=event["topic"], status=event["status"])
        elif kind in ("pause", "complete"):
            item = dict(reason=event["reason"])
        else:
            continue
        key = (kind, encode(item))
        entry = groups.setdefault(key, dict(kind=kind, **item, count=0))
        entry["count"] += 1
        entry["event"] = event["id"]
    return sorted(groups.values(), key=lambda item: item["event"])


def focused_facts(facts, capabilities, focus, *, full):
    allowed = set(capabilities) if full else focus
    result = {key: facts[key] for key in ("character_class", "stage") if facts.get(key)}
    skills = {name: skill for name, skill in facts.get("skills", {}).items() if name in allowed}
    if skills:
        result["skills"] = skills
    for key in ("requires_visible_slot", "unavailable"):
        names = [name for name in facts.get(key, []) if full or name in allowed]
        if names:
            result[key] = names
    return result


def query_for(goal, plan, state, help_event, detail, facts, public):
    # User intent and observable exceptions outrank the static list of authorized controls.
    stage = plan or {}
    observed = (help_event or {}).get("observed", {})
    signals = [*state.get("signals", []), *observed.get("signals", [])]
    parts = [
        goal,
        stage.get("objective"),
        stage.get("constraint"),
        detail.get("question"),
        detail.get("reason"),
        observed.get("inspection", {}).get("question"),
        facts.get("character_class"),
        *stage.get("actions", []),
    ]
    parts.extend(skill.get("display_name") for skill in facts.get("skills", {}).values())
    for signal in signals:
        value = signal.split("=")[-1]
        if value != "unknown":
            parts.append(value)
    query = " ".join(dict.fromkeys(str(item) for item in parts if item))
    tokens = set(terms(query))
    hits = {
        topic
        for topic in public["topics"]
        if topic in tokens
        or any(set(terms(alias)) <= tokens for alias in public.get("topic_aliases", {}).get(topic, []))
    }
    return query, hits
