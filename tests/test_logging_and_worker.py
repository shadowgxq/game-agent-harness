"""Unit tests for JSONL event logger, secret scrubbing, EvidenceStore, and LlamaCppWorkerClient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from game_agent_harness.clock import FakeClock
from game_agent_harness.contracts import (
    CandidateOption,
    CandidateSnapshot,
    Observation,
    Plan,
    ReleaseStatus,
)
from game_agent_harness.logging_store import EvidenceStore, JsonlEventLogger, scrub_sensitive_data
from game_agent_harness.risk_guard import RiskEvent
from game_agent_harness.worker import LlamaCppWorkerClient, WorkerError


def test_jsonl_logger_scrubs_secrets_and_base64(tmp_path: Path) -> None:
    clock = FakeClock(start_mono_ms=500)
    log_path = tmp_path / "events.jsonl"
    logger = JsonlEventLogger(log_path, clock)

    logger.log(
        "http_debug",
        {
            "api_key": "sk-secret1234567890abcdef",
            "headers": {"Authorization": "Bearer supersecrettoken12345"},
            "note": "raw token sk-anothersecret1234567890 and data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE=",
            "safe": "ok",
        },
    )
    text = log_path.read_text(encoding="utf-8")
    assert "sk-secret" not in text
    assert "supersecrettoken" not in text
    assert "sk-anothersecret" not in text
    assert "iVBORw0KGgo" not in text
    records = logger.read_all()
    assert len(records) == 1
    assert records[0]["payload"]["safe"] == "ok"
    assert records[0]["display_time"].endswith("+08:00")


def test_evidence_store_writes_sanitized_json_and_copies_frame(tmp_path: Path) -> None:
    clock = FakeClock(start_mono_ms=1000)
    frame_root = tmp_path / "frames"
    frame_root.mkdir()
    (frame_root / "f1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    logger = JsonlEventLogger(tmp_path / "events.jsonl", clock)
    store = EvidenceStore(tmp_path / "evidence", logger=logger)
    event = RiskEvent(
        kind="verification_or_unknown_modal",
        detected_mono_ms=1000,
        detected_display_time=clock.format_display_time(),
        observation_id="obs_1",
        frame_ref="f1.png",
        evidence_region=(10, 20, 300, 200),
        detector_version="reviewed_templates_v1",
        guard_epoch=2,
        action="pause_for_review",
        release_status=ReleaseStatus.API_ACCEPTED,
        detail="modal detected",
    )
    out = store.save_risk_event(event, frame_root=frame_root)
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["copied_frame"] == "epoch_2_f1.png"
    assert (tmp_path / "evidence" / "epoch_2_f1.png").is_file()


def test_llama_cpp_worker_client_parses_choice_and_never_logs_base64(tmp_path: Path) -> None:
    frame_path = tmp_path / "frame.png"
    frame_path.write_bytes(b"\x89PNG\r\n\x1a\n0123456789ABCDEF0123456789")

    captured: list[dict[str, Any]] = []

    def stub_transport(_url, _headers, payload, _timeout):
        captured.append(payload)
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"choice":"a"}'}}]}

    worker = LlamaCppWorkerClient(
        frame_root=tmp_path,
        enable_thinking=False,
        max_tokens=32,
        deadline_ms=900,
        transport=stub_transport,
    )
    obs = Observation("obs_1", "sess_1", 1000, "frame.png", scene_id="room_a")
    plan = Plan("p1", "sess_1", 1, 1, "到达 P2", 1000, 5000)
    snap = CandidateSnapshot(
        candidate_set_id="cs_1",
        session_id="sess_1",
        guard_epoch=1,
        observation_id="obs_1",
        created_mono_ms=1000,
        options=(
            CandidateOption("a", "traverse_edge", {"edge_id": "E01"}, "P0->P1"),
            CandidateOption("wait", "wait_and_observe", {}, "等待"),
        ),
    )

    choice = worker.select_choice(observation=obs, plan=plan, snapshot=snap, now_mono_ms=1010)
    assert choice.choice == "a"
    assert choice.guard_epoch == 1
    assert captured[0]["chat_template_kwargs"]["enable_thinking"] is False
    # Image was attached in request, but never logged in audit_log
    assert any(b["type"] == "image_url" for b in captured[0]["messages"][0]["content"])
    assert "base64" not in json.dumps(worker.audit_log)

    # Out-of-snapshot choice raises WorkerError
    bad_worker = LlamaCppWorkerClient(
        frame_root=tmp_path,
        transport=lambda _u, _h, _p, _t: {"choices": [{"finish_reason": "stop", "message": {"content": '{"choice":"z"}'}}]},
    )
    with pytest.raises(WorkerError, match="not in snapshot"):
        bad_worker.select_choice(observation=obs, plan=plan, snapshot=snap, now_mono_ms=1010)

    truncated = LlamaCppWorkerClient(
        frame_root=tmp_path,
        transport=lambda *_: {"choices": [{"finish_reason": "length", "message": {"content": '{"choice":"a"}'}}]},
    )
    with pytest.raises(WorkerError):
        truncated.select_choice(observation=obs, plan=plan, snapshot=snap, now_mono_ms=1010)
    with pytest.raises(WorkerError, match="loopback"):
        LlamaCppWorkerClient(url="http://local.example/v1/chat/completions")
    with pytest.raises(WorkerError, match="readable"):
        worker.select_choice(observation=Observation("obs_1", "sess_1", 1000, "missing.png"),
                             plan=plan, snapshot=snap, now_mono_ms=1010)
    assert len(captured) == 1
    assert scrub_sensitive_data({"token": "abc"})["token"] == "[REDACTED]"
