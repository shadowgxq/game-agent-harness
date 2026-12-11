"""Local llama.cpp Qwen Worker client implementing WorkerClient protocol."""

from __future__ import annotations

import base64
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
import urllib.error
import urllib.request

from game_agent_harness.contracts import CandidateSnapshot, Choice, Observation, Plan
from game_agent_harness.evals import parse_choice_json


class WorkerError(RuntimeError):
    """Raised when the local Worker endpoint fails or returns an invalid choice."""


WorkerTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _default_worker_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise WorkerError(f"Worker HTTP error status={exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise WorkerError(f"Worker network/timeout error: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WorkerError("Worker response was not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise WorkerError("Worker response root must be a JSON object")
    return parsed


def serialize_runtime_choice_prompt(
    *,
    plan: Plan,
    observation: Observation,
    snapshot: CandidateSnapshot,
) -> str:
    """Serialize Goal + State + CandidateSnapshot matching skill_choice_v1 prompt format."""
    lines = [
        f"Goal: {plan.goal}",
        f"Scene: {observation.scene_id or 'unknown'}",
        f"CandidateSet: {snapshot.candidate_set_id}",
    ]
    if observation.unknown_fields:
        lines.append(f"UnknownFields: {', '.join(observation.unknown_fields)}")
    lines.append("Candidates:")
    for opt in snapshot.options:
        args_str = json.dumps(opt.args, ensure_ascii=False, sort_keys=True)
        lines.append(f"- {opt.id} | skill={opt.skill} | args={args_str} | {opt.description}")
    lines.append('Respond with strict JSON only: {"choice":"<candidate_id>"}')
    return "\n".join(lines)


def _encode_image_data_url(frame_path: Path) -> str:
    suffix = frame_path.suffix.lower()
    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(frame_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class LlamaCppWorkerClient:
    """Local OpenAI-compatible llama.cpp vision Worker client.

    Enforces single-image, non-thinking mode, strict JSON choice parsing,
    and never stores or logs base64 image payloads in audit records.
    """

    def __init__(
        self,
        *,
        url: str = "http://127.0.0.1:8080/v1/chat/completions",
        model: str = "game-worker",
        frame_root: Optional[Path] = None,
        enable_thinking: bool = False,
        max_tokens: int = 32,
        deadline_ms: int = 900,
        transport: Optional[WorkerTransport] = None,
    ) -> None:
        self._url = url
        self._model = model
        self._frame_root = frame_root
        self._enable_thinking = bool(enable_thinking)
        self._max_tokens = int(max_tokens)
        self._deadline_ms = int(deadline_ms)
        self._transport = transport or _default_worker_transport
        self._counter = itertools.count(1)
        self._audit_log: list[dict[str, Any]] = []

    @property
    def audit_log(self) -> tuple[dict[str, Any], ...]:
        """Sanitized call log (never contains image Base64)."""
        return tuple(self._audit_log)

    def _resolve_frame_path(self, frame_ref: str) -> Path:
        p = Path(frame_ref)
        if p.is_absolute():
            return p
        return (self._frame_root / p) if self._frame_root is not None else p

    def select_choice(
        self,
        *,
        observation: Observation,
        plan: Plan,
        snapshot: CandidateSnapshot,
        now_mono_ms: int,
    ) -> Choice:
        prompt_text = serialize_runtime_choice_prompt(
            plan=plan,
            observation=observation,
            snapshot=snapshot,
        )
        content: list[dict[str, Any]] = []
        frame_path = self._resolve_frame_path(observation.frame_ref)
        if frame_path.is_file():
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _encode_image_data_url(frame_path)},
                }
            )
        content.append({"type": "text", "text": prompt_text})

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
            "messages": [{"role": "user", "content": content}],
        }
        headers = {"Content-Type": "application/json"}

        resp = self._transport(self._url, headers, payload, self._deadline_ms / 1000.0)
        raw_text = self._extract_text(resp)
        chosen_id = parse_choice_json(raw_text)
        if chosen_id is None:
            self._audit_log.append(
                {
                    "mono_ms": now_mono_ms,
                    "candidate_set_id": snapshot.candidate_set_id,
                    "status": "invalid_json",
                }
            )
            raise WorkerError(f"Worker output was not valid choice JSON: {raw_text!r}")

        if snapshot.get(chosen_id) is None:
            self._audit_log.append(
                {
                    "mono_ms": now_mono_ms,
                    "candidate_set_id": snapshot.candidate_set_id,
                    "status": "choice_out_of_snapshot",
                    "choice": chosen_id,
                }
            )
            raise WorkerError(
                f"Worker selected {chosen_id!r} not in snapshot {snapshot.candidate_set_id!r}"
            )

        self._audit_log.append(
            {
                "mono_ms": now_mono_ms,
                "candidate_set_id": snapshot.candidate_set_id,
                "guard_epoch": snapshot.guard_epoch,
                "status": "ok",
                "choice": chosen_id,
            }
        )
        return Choice(
            choice_id=f"wchoice_{next(self._counter)}",
            session_id=snapshot.session_id,
            guard_epoch=snapshot.guard_epoch,
            plan_generation=plan.plan_generation,
            candidate_set_id=snapshot.candidate_set_id,
            observation_id=observation.observation_id,
            choice=chosen_id,
            created_mono_ms=now_mono_ms,
            expires_mono_ms=now_mono_ms + self._deadline_ms,
            source=f"llama_cpp:{self._model}",
        )

    @staticmethod
    def _extract_text(resp: Mapping[str, Any]) -> str:
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                msg = first.get("message")
                if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                    return msg["content"]
        raise WorkerError("Unable to extract message content from Worker response")
