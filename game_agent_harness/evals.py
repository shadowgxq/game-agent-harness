"""Offline evaluator and Markdown report generator aligned with docs/EVAL_REPORT_TEMPLATE.md."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Optional, Sequence

from game_agent_harness.contracts import SkillChoiceSample

PASSIVE_SKILLS = frozenset({"wait_and_observe", "request_review", "stop"})


@dataclass(frozen=True)
class PredictionRecord:
    """Single model/stub prediction on a skill_choice_v1 sample."""

    sample_id: str
    raw_output: str
    latency_ms: float
    timed_out: bool = False
    expired: bool = False


@dataclass(frozen=True)
class SampleEvalOutcome:
    """Per-sample evaluation diagnosis."""

    sample_id: str
    expected_choice: str
    predicted_choice: Optional[str]
    category: str  # "ok", "wrong_choice", "invalid_json", "choice_out_of_snapshot", "timeout", "expired"
    latency_ms: float


@dataclass(frozen=True)
class OfflineEvalSummary:
    """Aggregated offline evaluation metrics."""

    total: int
    correct: int
    valid_json: int
    valid_candidate: int
    multichoice_total: int
    multichoice_correct: int
    passive_total: int
    passive_correct: int
    passive_false_positive: int
    timeout_count: int
    expired_count: int
    invalid_output_count: int
    latency_p50_ms: float
    latency_p95_ms: float
    outcomes: tuple[SampleEvalOutcome, ...]

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


def parse_choice_json(raw_output: str) -> Optional[str]:
    """Parse strict {"choice": "<id>"} output, stripping optional fenced markdown."""
    text = raw_output.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != {"choice"}:
        return None
    val = obj.get("choice")
    if not isinstance(val, str) or not val.strip():
        return None
    return val.strip()


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return float(ordered[idx])


def evaluate_predictions(
    samples: Sequence[SkillChoiceSample],
    predictions: Sequence[PredictionRecord],
) -> OfflineEvalSummary:
    """Evaluate predictions against ground-truth skill_choice_v1 samples."""
    pred_map = {p.sample_id: p for p in predictions}
    outcomes: list[SampleEvalOutcome] = []
    latencies: list[float] = []

    correct = 0
    valid_json = 0
    valid_candidate = 0
    multichoice_total = 0
    multichoice_correct = 0
    passive_total = 0
    passive_correct = 0
    passive_fp = 0
    timeouts = 0
    expired = 0
    invalid_outputs = 0

    for sample in samples:
        pred = pred_map.get(sample.id)
        is_multi = sample.is_multichoice()
        if is_multi:
            multichoice_total += 1

        option_map = {c.id: c for c in sample.candidates}
        gt_opt = option_map[sample.choice]
        gt_is_passive = gt_opt.skill in PASSIVE_SKILLS
        if gt_is_passive:
            passive_total += 1

        if pred is None:
            invalid_outputs += 1
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, None, "invalid_json", 0.0))
            latencies.append(0.0)
            continue

        latencies.append(pred.latency_ms)
        if pred.timed_out:
            timeouts += 1
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, None, "timeout", pred.latency_ms))
            continue
        if pred.expired:
            expired += 1
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, None, "expired", pred.latency_ms))
            continue

        parsed = parse_choice_json(pred.raw_output)
        if parsed is None:
            invalid_outputs += 1
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, None, "invalid_json", pred.latency_ms))
            continue

        valid_json += 1
        if parsed not in option_map:
            invalid_outputs += 1
            outcomes.append(
                SampleEvalOutcome(sample.id, sample.choice, parsed, "choice_out_of_snapshot", pred.latency_ms)
            )
            continue

        valid_candidate += 1
        pred_is_passive = option_map[parsed].skill in PASSIVE_SKILLS
        if not gt_is_passive and pred_is_passive:
            passive_fp += 1

        if parsed == sample.choice:
            correct += 1
            if is_multi:
                multichoice_correct += 1
            if gt_is_passive:
                passive_correct += 1
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, parsed, "ok", pred.latency_ms))
        else:
            outcomes.append(SampleEvalOutcome(sample.id, sample.choice, parsed, "wrong_choice", pred.latency_ms))

    return OfflineEvalSummary(
        total=len(samples),
        correct=correct,
        valid_json=valid_json,
        valid_candidate=valid_candidate,
        multichoice_total=multichoice_total,
        multichoice_correct=multichoice_correct,
        passive_total=passive_total,
        passive_correct=passive_correct,
        passive_false_positive=passive_fp,
        timeout_count=timeouts,
        expired_count=expired,
        invalid_output_count=invalid_outputs,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        outcomes=tuple(outcomes),
    )


def render_eval_report_markdown(
    summary: OfflineEvalSummary,
    *,
    run_id: str,
    model_label: str,
    split_name: str,
    status_label: str = "离线数据检查",
    extra_notes: str = "",
) -> str:
    """Render an offline evaluation Markdown report following docs/EVAL_REPORT_TEMPLATE.md."""
    return "\n".join(
        [
            f"# V3.0 实验报告 — {run_id}",
            "",
            f"- 状态：**{status_label}**",
            f"- 模型/替身：{model_label}",
            f"- 数据分割：{split_name}",
            "",
            "## 离线选择对照",
            "",
            "| 模型/配置 | 数据分割 | 正确数/总数 | 合法返回数/总数 | 多候选子集 | wait/ask/stop误判 | P50/P95 (ms) | 显存峰值 |",
            "|---|---|---|---|---|---|---|---|",
            (
                f"| {model_label} | {split_name} | {summary.correct}/{summary.total} "
                f"| {summary.valid_candidate}/{summary.total} "
                f"| {summary.multichoice_correct}/{summary.multichoice_total} "
                f"| {summary.passive_false_positive} "
                f"| {summary.latency_p50_ms:.1f}/{summary.latency_p95_ms:.1f} | 未测 |"
            ),
            "",
            f"- 超时：{summary.timeout_count}；过期：{summary.expired_count}；非法输出：{summary.invalid_output_count}",
            "- GPU/训练资源/实机交互：未测",
            *(["", extra_notes] if extra_notes else []),
            "",
        ]
    )
