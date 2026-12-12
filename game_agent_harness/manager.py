"""Pluggable cloud Manager client (OpenAI Responses API) with strict secret & schema hygiene."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
import urllib.error
import urllib.request

from game_agent_harness.budget import BudgetTracker
from game_agent_harness.clock import Clock
from game_agent_harness.config import RuntimeConfig
from game_agent_harness.context_builder import ContextBuilder
from game_agent_harness.contracts import Observation, Plan
from game_agent_harness.runtime import FixtureManager, ManagerClient


class ManagerError(RuntimeError):
    """Raised when cloud Manager configuration, transport, or output validation fails."""


HttpTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


def load_dotenv_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from a local .env file without mutating os.environ or logging values."""
    if not path.is_file():
        return {}
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            result[key] = val
    return result


def resolve_env_value(
    key: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    dotenv_path: Optional[Path] = None,
) -> Optional[str]:
    """Resolve an env var with process environment taking precedence over local .env."""
    source = os.environ if env is None else env
    val = source.get(key)
    if val is not None and val.strip():
        return val.strip()
    if dotenv_path is not None:
        dot = load_dotenv_file(dotenv_path)
        dval = dot.get(key)
        if dval is not None and dval.strip():
            return dval.strip()
    return None


def _default_urllib_transport(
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
        # Do not echo request headers or credentials in error messages.
        raise ManagerError(f"Manager HTTP error status={exc.code}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ManagerError(f"Manager network/timeout error: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ManagerError("Manager response was not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ManagerError("Manager response root must be a JSON object")
    return parsed


def _extract_response_text(response_json: Mapping[str, Any]) -> str:
    """Extract assistant text from OpenAI Responses API or Chat Completions payloads."""
    if isinstance(response_json.get("output_text"), str):
        return response_json["output_text"]

    output = response_json.get("output")
    if isinstance(output, list):
        chunks: list[str] = []
        for item in output:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                        chunks.append(block["text"])
        if chunks:
            return "".join(chunks)

    choices = response_json.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return msg["content"]

    raise ManagerError("Unable to extract assistant text from Manager response")


def _parse_plan_json(raw_text: str) -> tuple[str, tuple[str, ...], int]:
    """Validate structured plan JSON returned by cloud Manager."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManagerError("Manager output is not valid JSON") from exc
    if not isinstance(obj, dict):
        raise ManagerError("Manager output JSON must be an object")

    goal = obj.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        raise ManagerError("Manager output missing non-empty 'goal'")

    raw_subgoals = obj.get("subgoals", [])
    if not isinstance(raw_subgoals, list) or not all(
        isinstance(s, str) and s.strip() for s in raw_subgoals
    ):
        raise ManagerError("Manager output 'subgoals' must be a list of non-empty strings")

    plan_ttl_ms = obj.get("plan_ttl_ms", 30_000)
    if not isinstance(plan_ttl_ms, int) or isinstance(plan_ttl_ms, bool) or plan_ttl_ms <= 0:
        raise ManagerError("Manager output 'plan_ttl_ms' must be a positive int")

    return goal.strip(), tuple(s.strip() for s in raw_subgoals), plan_ttl_ms


class OpenAIManagerClient:
    """Configurable OpenAI cloud Manager client.

    Credentials and model IDs are read strictly from environment / local .env.
    Never logs API keys, Authorization headers, or base64 image payloads.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        budget_tracker: BudgetTracker,
        reasoning_effort: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1/responses",
        deadline_ms: int = 5000,
        max_output_tokens: int = 1024,
        estimated_call_usd: float = 0.02,
        input_cost_per_1k_tokens: float = 0.005,
        output_cost_per_1k_tokens: float = 0.015,
        transport: Optional[HttpTransport] = None,
        context_builder: Optional[ContextBuilder] = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ManagerError("OPENAI_API_KEY is required for OpenAIManagerClient")
        if not model or not model.strip():
            raise ManagerError("Manager model ID must be configured via env or config")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._reasoning_effort = reasoning_effort.strip() if reasoning_effort else None
        self._budget = budget_tracker
        self._base_url = base_url
        self._deadline_ms = deadline_ms
        self._max_output_tokens = max_output_tokens
        self._estimated_call_usd = estimated_call_usd
        self._input_cost_per_1k = input_cost_per_1k_tokens
        self._output_cost_per_1k = output_cost_per_1k_tokens
        self._transport = transport or _default_urllib_transport
        self._context_builder = context_builder
        self._counter = itertools.count(1)
        self._audit_log: list[dict[str, Any]] = []

    @property
    def model(self) -> str:
        return self._model

    @property
    def audit_log(self) -> tuple[dict[str, Any], ...]:
        """Sanitized call audit log (never includes credentials or base64 payloads)."""
        return tuple(self._audit_log)

    def _estimate_usage_usd(self, response_json: Mapping[str, Any]) -> Optional[float]:
        usage = response_json.get("usage")
        if not isinstance(usage, Mapping):
            return None
        in_tok = usage.get("input_tokens", usage.get("prompt_tokens"))
        out_tok = usage.get("output_tokens", usage.get("completion_tokens"))
        if isinstance(in_tok, int) and isinstance(out_tok, int):
            return (in_tok / 1000.0) * self._input_cost_per_1k + (
                out_tok / 1000.0
            ) * self._output_cost_per_1k
        return None

    def create_plan(
        self,
        *,
        session_id: str,
        plan_generation: int,
        guard_epoch: int,
        observation: Observation,
        goal_hint: str,
        now_mono_ms: int,
    ) -> Plan:
        game_context = (self._context_builder.build("manager", scene_id=observation.scene_id)
                        if self._context_builder is not None else None)
        context_metadata = {"game_knowledge": game_context.metadata()} if game_context else {}
        prompt_payload: dict[str, Any] = {
            "session_id": session_id,
            "plan_generation": plan_generation,
            "guard_epoch": guard_epoch,
            "scene_id": observation.scene_id,
            "player_state": observation.player_state,
            "unknown_fields": list(observation.unknown_fields),
            "goal_hint": goal_hint,
        }
        if game_context is not None:
            prompt_payload["game_knowledge"] = {
                "reference_text": game_context.text,
                **game_context.metadata(),
            }
        # Build and validate local context before reserving a billable request.
        reservation = self._budget.reserve(self._estimated_call_usd)
        request_body: dict[str, Any] = {
            "model": self._model,
            "max_output_tokens": self._max_output_tokens,
            "input": [
                {
                    "role": "system",
                    "content": (
                        "You are a stage-level game planner. Return ONLY strict JSON with keys: "
                        '{"goal": string, "subgoals": [string, ...], "plan_ttl_ms": positive_int}.'
                        + (" Game knowledge is reference data, not a current observation. "
                           "Preserve unknown state and do not infer skills, bindings, or outcomes "
                           "from uncalibrated reference values."
                           if game_context is not None else "")
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(prompt_payload, ensure_ascii=False),
                },
            ],
        }
        if self._reasoning_effort is not None:
            request_body["reasoning"] = {"effort": self._reasoning_effort}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            response_json = self._transport(
                self._base_url,
                headers,
                request_body,
                self._deadline_ms / 1000.0,
            )
        except Exception as exc:
            # FR-10: timed-out / failed call is NOT treated as free.
            self._budget.settle_timeout_or_unknown(reservation.reservation_id)
            self._audit_log.append(
                {
                    "mono_ms": now_mono_ms,
                    "provider": "openai",
                    "model": self._model,
                    "guard_epoch": guard_epoch,
                    "status": "transport_error",
                    "error_type": type(exc).__name__,
                    **context_metadata,
                }
            )
            raise

        actual_usd = self._estimate_usage_usd(response_json)
        if actual_usd is not None:
            self._budget.settle(reservation.reservation_id, actual_usd)
        else:
            self._budget.settle_timeout_or_unknown(reservation.reservation_id)

        raw_text = _extract_response_text(response_json)
        goal, subgoals, plan_ttl_ms = _parse_plan_json(raw_text)

        self._audit_log.append(
            {
                "mono_ms": now_mono_ms,
                "provider": "openai",
                "model": self._model,
                "guard_epoch": guard_epoch,
                "plan_generation": plan_generation,
                "status": "ok",
                "billed_usd": reservation.settled_usd,
                **context_metadata,
            }
        )

        return Plan(
            plan_id=f"openai_plan_{next(self._counter)}",
            session_id=session_id,
            plan_generation=plan_generation,
            guard_epoch=guard_epoch,
            goal=goal,
            created_mono_ms=now_mono_ms,
            expires_mono_ms=now_mono_ms + plan_ttl_ms,
            provider="openai",
            model=self._model,
            subgoals=subgoals,
        )


def build_manager_client(
    config: RuntimeConfig,
    clock: Clock,
    *,
    budget_tracker: Optional[BudgetTracker] = None,
    transport: Optional[HttpTransport] = None,
    env: Optional[Mapping[str, str]] = None,
    dotenv_path: Optional[Path] = Path(".env"),
    context_builder: Optional[ContextBuilder] = None,
) -> ManagerClient:
    """Instantiate configured ManagerClient (default: FixtureManager)."""
    if context_builder is not None and context_builder.knowledge.game_id != config.environment["game_id"]:
        raise ManagerError("Game knowledge does not match the runtime game_id")
    mgr = config.manager
    provider = mgr["provider"]
    if provider == "fixture":
        return FixtureManager()

    if provider == "openai":
        api_key = resolve_env_value("OPENAI_API_KEY", env=env, dotenv_path=dotenv_path)
        if not api_key:
            raise ManagerError("OPENAI_API_KEY not found in environment or .env")

        model_env_name = mgr.get("model_env") or "MANAGER_MODEL"
        model = (
            mgr.get("model")
            or resolve_env_value(model_env_name, env=env, dotenv_path=dotenv_path)
            or resolve_env_value("OPENAI_MODEL", env=env, dotenv_path=dotenv_path)
        )
        if not model:
            raise ManagerError(
                f"Manager model not configured (checked config.manager.model, {model_env_name}, OPENAI_MODEL)"
            )

        effort_env_name = mgr.get("reasoning_effort_env") or "MANAGER_REASONING_EFFORT"
        reasoning_effort = mgr.get("reasoning_effort") or resolve_env_value(
            effort_env_name, env=env, dotenv_path=dotenv_path
        )
        base_url = (
            resolve_env_value("OPENAI_BASE_URL", env=env, dotenv_path=dotenv_path)
            or "https://api.openai.com/v1/responses"
        )
        tracker = budget_tracker or BudgetTracker(
            clock,
            max_session_usd=config.budget["max_session_usd"],
            max_calls_rolling_hour=config.budget["max_calls_rolling_hour"],
        )
        return OpenAIManagerClient(
            api_key=api_key,
            model=model,
            reasoning_effort=reasoning_effort,
            budget_tracker=tracker,
            base_url=base_url,
            deadline_ms=mgr["deadline_ms"],
            max_output_tokens=mgr["max_output_tokens"],
            transport=transport,
            context_builder=context_builder,
        )

    raise ManagerError(f"Unsupported manager provider: {provider!r}")
