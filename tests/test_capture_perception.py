"""Unit tests for pure-vision capture sources, calibrated perception, and template risk detector."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

from game_agent_harness.capture import (
    CaptureError,
    OfflineFrameEntry,
    OfflineFrameSource,
    WindowsDesktopCaptureSource,
)
from game_agent_harness.clock import FakeClock
from game_agent_harness.perception import (
    CalibratedEdge,
    CalibratedSceneSpec,
    PlatformRegion,
    RegisteredRiskTemplate,
    ScenePerception,
    TemplateRiskDetector,
)


def test_offline_frame_source_preserves_original_timestamp_on_duplicate(tmp_path: Path) -> None:
    (tmp_path / "f1.bin").write_bytes(b"frame-content-A")
    (tmp_path / "f2.bin").write_bytes(b"frame-content-A")  # duplicate content
    (tmp_path / "f3.bin").write_bytes(b"frame-content-B")  # new content

    src = OfflineFrameSource(
        entries=(
            OfflineFrameEntry("f1.bin", pts_ms=0),
            OfflineFrameEntry("f2.bin", pts_ms=200),
            OfflineFrameEntry("f3.bin", pts_ms=250),
        ),
        root_dir=tmp_path,
        origin_mono_ms=1000,
    )
    fr1 = src.next_frame()
    fr2 = src.next_frame()
    fr3 = src.next_frame()
    assert fr1 is not None and fr2 is not None and fr3 is not None
    assert fr1.captured_mono_ms == 1000 and fr1.is_duplicate_frame is False
    # Duplicate frame must NOT be re-stamped to 1200!
    assert fr2.captured_mono_ms == 1000 and fr2.is_duplicate_frame is True
    assert fr3.captured_mono_ms == 1250 and fr3.is_duplicate_frame is False
    assert src.next_frame() is None


def test_windows_capture_source_rejects_non_win32_and_handles_mock_camera() -> None:
    clock = FakeClock(start_mono_ms=500)
    if sys.platform != "win32":
        with pytest.raises(CaptureError, match="requires Windows"):
            WindowsDesktopCaptureSource(clock)

    frames = [b"pix1", b"pix1", None]

    class _MockCam:
        def grab(self):
            return frames.pop(0)

    src = WindowsDesktopCaptureSource(clock, camera_factory=_MockCam)
    f1 = src.next_frame()
    clock.advance(150)
    f2 = src.next_frame()
    clock.advance(50)
    f3 = src.next_frame()
    assert f1 is not None and f2 is not None and f3 is not None
    assert f1.captured_mono_ms == 500 and f1.backend_healthy is True
    assert f2.captured_mono_ms == 500 and f2.is_duplicate_frame is True
    assert f3.backend_healthy is False


def test_scene_perception_and_template_risk_detector(tmp_path: Path) -> None:
    scene = CalibratedSceneSpec(
        scene_id="ori2_room_a",
        client_size=(1280, 720),
        platforms=(
            PlatformRegion("P0", 0.0, 0.5, 0.4, 1.0),
            PlatformRegion("P1", 0.45, 0.3, 0.8, 0.7),
        ),
        edges=(
            CalibratedEdge("E01", "P0", "P1", "traverse_edge", "right", "从 P0 到 P1"),
            CalibratedEdge("E02", "P0", "P2", "traverse_edge", "left", "从 P0 到 P2"),
        ),
    )
    perception = ScenePerception(scene)
    (tmp_path / "f1.png").write_bytes(b"clean-frame-1")
    (tmp_path / "f2.png").write_bytes(b"modal-CAPTCHA-banner")
    src = OfflineFrameSource(
        (OfflineFrameEntry("f1.png", 0), OfflineFrameEntry("f2.png", 100)),
        root_dir=tmp_path,
        origin_mono_ms=1000,
    )

    fr1 = src.next_frame()
    assert fr1 is not None
    obs1 = perception.estimate_observation(fr1, session_id="s1", detected_player_px=(256, 540))
    assert obs1.player_state["platform_id"] == "P0"
    assert "velocity" in obs1.unknown_fields  # single frame -> unknown velocity

    cands = perception.build_candidates(obs1, blocked_edges=("E02",))
    cand_skills = [c.skill for c in cands]
    assert cand_skills == ["traverse_edge", "wait_and_observe", "request_review"]
    assert cands[0].args["edge_id"] == "E01"

    fr2 = src.next_frame()
    assert fr2 is not None
    obs2 = perception.estimate_observation(fr2, session_id="s1", detected_player_px=(384, 540))
    assert "velocity_norm_per_s" in obs2.player_state
    assert "velocity" not in obs2.unknown_fields

    detector = TemplateRiskDetector(
        templates=(
            RegisteredRiskTemplate(
                name="captcha_modal",
                alert_kind="verification",
                byte_marker=b"CAPTCHA",
                evidence_region=(100, 100, 500, 400),
            ),
            RegisteredRiskTemplate(
                name="hash_match",
                alert_kind="warning",
                content_sha256=hashlib.sha256(b"never-matches").hexdigest(),
            ),
        )
    )
    assert detector.detect(fr1) == ()
    alerts = detector.detect(fr2)
    assert len(alerts) == 1
    assert alerts[0].kind == "verification"
    assert alerts[0].evidence_region == (100, 100, 500, 400)
