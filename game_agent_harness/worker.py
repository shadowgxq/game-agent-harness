"""Local llama.cpp Qwen Worker client implementing WorkerClient protocol."""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional
import time
from urllib.parse import urlsplit

import httpx

from game_agent_harness.contracts import CandidateSnapshot, Choice, Observation, Plan
from game_agent_harness.dataset import DatasetValidationError, serialize_choice_input
from game_agent_harness.evals import parse_choice_json

if TYPE_CHECKING:
    from game_agent_harness.context_builder import ContextBuilder


class WorkerError(RuntimeError):
    """Raised when the local Worker endpoint fails or returns an invalid choice."""


class WorkerDeadlineError(WorkerError):
    """The request exceeded its wall-clock budget."""


WorkerTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def _default_worker_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    if client is None:
        with httpx.Client(trust_env=False, follow_redirects=False) as session:
            return _default_worker_transport(url, headers, payload, timeout_s, client=session)
    try:
        resp = client.post(url, json=payload, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise WorkerError(f"Worker HTTP error status={exc.response.status_code}") from None
    except httpx.TimeoutException:
        raise WorkerDeadlineError("Worker request timed out") from None
    except httpx.HTTPError as exc:
        raise WorkerError(f"Worker network error: {type(exc).__name__}") from None
    try:
        parsed = resp.json()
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
    context_builder: Optional[ContextBuilder] = None,
) -> str:
    """Serialize Goal + State + CandidateSnapshot matching skill_choice_v1 prompt format."""
    try:
        return serialize_choice_input(
            goal=plan.goal, candidate_set_id=snapshot.candidate_set_id,
            candidates=snapshot.options, scene_id=observation.scene_id,
            unknown_fields=observation.unknown_fields, visible_state=observation.player_state,
            context_builder=context_builder,
        )
    except DatasetValidationError as exc:
        raise WorkerError("Invalid pre-decision prompt fields") from exc


def _encode_image_data_url(raw: bytes, expected_sha256: Optional[str] = None) -> str:
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise DatasetValidationError("Worker image SHA256 mismatch after bundle verification")
    if len(raw) > 16 * 1024 * 1024:
        raise WorkerError("Worker image exceeds 16 MiB")
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise WorkerError("Worker image must be PNG or JPEG")
    b64 = base64.b64encode(raw).decode("ascii")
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
        expected_frame_hashes: Optional[Mapping[str, str]] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        endpoint = urlsplit(url)
        if (endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1"}
                or endpoint.username is not None or endpoint.password is not None
                or endpoint.path != "/v1/chat/completions" or endpoint.query or endpoint.fragment):
            raise WorkerError("Worker URL must be literal loopback HTTP /v1/chat/completions")
        if deadline_ms <= 0 or max_tokens <= 0 or enable_thinking:
            raise WorkerError("Worker requires positive limits and non-thinking mode")
        self._url = url
        self._model = model
        self._frame_root = frame_root
        self._expected_frame_hashes = None if expected_frame_hashes is None else dict(expected_frame_hashes)
        self._context_builder = context_builder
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
        if self._frame_root is None:
            return p
        root = self._frame_root.resolve()
        resolved = (root / p).resolve()
        if not resolved.is_relative_to(root):
            raise WorkerError("Image path escapes the configured frame root")
        return resolved

    def select_choice(
        self,
        *,
        observation: Observation,
        plan: Plan,
        snapshot: CandidateSnapshot,
        now_mono_ms: int,
        image_bytes: Optional[bytes] = None,
    ) -> Choice:
        started = time.perf_counter()
        prompt_text = serialize_runtime_choice_prompt(
            plan=plan,
            observation=observation,
            snapshot=snapshot,
            context_builder=self._context_builder,
        )
        audit_context = {}
        if self._context_builder is not None:
            audit_context["game_knowledge"] = self._context_builder.build(
                "worker", scene_id=observation.scene_id,
                candidate_skills=tuple(value for option in snapshot.options for value in (option.id, option.skill)),
            ).metadata()
        if image_bytes is None:
            frame_path = self._resolve_frame_path(observation.frame_ref)
            try:
                with frame_path.open("rb") as image:
                    image_bytes = image.read(16 * 1024 * 1024 + 1)
            except OSError:
                raise WorkerError("Worker requires a readable pre-decision image") from None
        expected_hash = None
        if self._expected_frame_hashes is not None:
            expected_hash = self._expected_frame_hashes.get(observation.frame_ref)
            if expected_hash is None:
                raise DatasetValidationError("Worker image is absent from the frozen file list")
        raw_text = self.request_visual_json(
            prompt_text=prompt_text, image_bytes=image_bytes, started=started, name="skill_choice_v1",
            expected_hash=expected_hash,
            schema={
                "type": "object", "additionalProperties": False,
                "required": ["choice"], "properties": {
                    "choice": {"type": "string", "enum": list(snapshot.option_ids())},
                },
            },
        )
        chosen_id = parse_choice_json(raw_text)
        if chosen_id is None:
            self._audit_log.append(
                {
                    "mono_ms": now_mono_ms,
                    "candidate_set_id": snapshot.candidate_set_id,
                    "status": "invalid_json",
                    **audit_context,
                }
            )
            raise WorkerError("Worker output was not valid choice JSON")

        if snapshot.get(chosen_id) is None:
            self._audit_log.append(
                {
                    "mono_ms": now_mono_ms,
                    "candidate_set_id": snapshot.candidate_set_id,
                    "status": "choice_out_of_snapshot",
                    **audit_context,
                }
            )
            raise WorkerError("Worker choice is not in snapshot")

        self._audit_log.append(
            {
                "mono_ms": now_mono_ms,
                "candidate_set_id": snapshot.candidate_set_id,
                "guard_epoch": snapshot.guard_epoch,
                "status": "ok",
                "choice": chosen_id,
                **audit_context,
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

    def request_visual_json(
        self, *, prompt_text: str, image_bytes: bytes, started: float,
        name: str, schema: dict[str, Any], expected_hash: Optional[str] = None,
        output_tokens: int | None = None,
    ) -> str:
        """Shared local vision transport. Each caller validates its own response."""
        content = [
            {"type": "image_url", "image_url": {"url": _encode_image_data_url(image_bytes, expected_hash)}},
            {"type": "text", "text": prompt_text},
        ]

        return self._request_json(content, name, schema, started, output_tokens)

    def _request_json(self, content, name, schema, started, output_tokens):
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.0,
            "stream": False,
            "max_tokens": output_tokens or self._max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": name, "strict": True, "schema": schema,
            }},
            "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
            "messages": [{"role": "user", "content": content}],
        }
        headers = {"Content-Type": "application/json"}

        remaining_s = self._deadline_ms / 1000.0 - (time.perf_counter() - started)
        if remaining_s <= 0:
            raise WorkerDeadlineError("Worker deadline exceeded during request preparation")
        resp = self._transport(self._url, headers, payload, remaining_s)
        if (time.perf_counter() - started) * 1000 >= self._deadline_ms:
            raise WorkerDeadlineError("Worker response arrived after the deadline")
        return self._extract_text(resp)

    @staticmethod
    def _extract_text(resp: Mapping[str, Any]) -> str:
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping) and first.get("finish_reason") == "stop":
                msg = first.get("message")
                if (isinstance(msg, Mapping) and isinstance(msg.get("content"), str)
                        and not any(msg.get(key) for key in ("reasoning_content", "reasoning", "tool_calls"))):
                    return msg["content"]
        raise WorkerError("Unable to extract message content from Worker response")
