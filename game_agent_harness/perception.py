"""Pure-vision calibrated scene perception, candidate generation, and template risk detection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Optional, Sequence

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.contracts import CandidateOption, Observation
from game_agent_harness.risk_guard import VisibleAlert


@dataclass(frozen=True)
class PlatformRegion:
    """Calibrated visible platform bounding box in normalized [0, 1] coordinates."""

    platform_id: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def contains(self, nx: float, ny: float) -> bool:
        return self.x_min <= nx <= self.x_max and self.y_min <= ny <= self.y_max


@dataclass(frozen=True)
class CalibratedEdge:
    """Verified short-skill transition between two calibrated platforms."""

    edge_id: str
    from_platform: str
    to_platform: str
    skill: str
    key: str
    description: str


@dataclass(frozen=True)
class CalibratedSceneSpec:
    """Calibrated single-scene map used for pure-vision state estimation and candidate generation."""

    scene_id: str
    client_size: tuple[int, int]
    platforms: tuple[PlatformRegion, ...]
    edges: tuple[CalibratedEdge, ...]

    def to_normalized(self, px: float, py: float) -> tuple[float, float]:
        w, h = self.client_size
        return px / float(w), py / float(h)

    def locate_platform(self, nx: float, ny: float) -> Optional[str]:
        for plat in self.platforms:
            if plat.contains(nx, ny):
                return plat.platform_id
        return None


class ScenePerception:
    """Pure-vision state estimator and legal candidate builder.

    Explicitly records unknown_fields when player position or velocity cannot be
    reliably estimated from visible frames (never fabricates hidden game state).
    """

    def __init__(self, scene: CalibratedSceneSpec) -> None:
        self._scene = scene
        self._last_pos: Optional[tuple[float, float, int]] = None

    def estimate_observation(
        self,
        frame: CapturedFrame,
        *,
        session_id: str,
        detected_player_px: Optional[tuple[float, float]] = None,
    ) -> Observation:
        """Convert a CapturedFrame + optional visual player detection into an Observation."""
        unknown: list[str] = []
        player_state: dict[str, Any] = {}

        if detected_player_px is None:
            unknown.extend(["player_pos", "platform_id", "velocity"])
        else:
            nx, ny = self._scene.to_normalized(detected_player_px[0], detected_player_px[1])
            plat = self._scene.locate_platform(nx, ny)
            player_state["pos_norm"] = [round(nx, 4), round(ny, 4)]
            if plat is None:
                unknown.append("platform_id")
            else:
                player_state["platform_id"] = plat

            if self._last_pos is not None and frame.captured_mono_ms > self._last_pos[2]:
                dt_s = (frame.captured_mono_ms - self._last_pos[2]) / 1000.0
                vx = (nx - self._last_pos[0]) / dt_s
                vy = (ny - self._last_pos[1]) / dt_s
                player_state["velocity_norm_per_s"] = [round(vx, 4), round(vy, 4)]
            else:
                unknown.append("velocity")
            self._last_pos = (nx, ny, frame.captured_mono_ms)

        return Observation(
            observation_id=frame.frame_id,
            session_id=session_id,
            captured_mono_ms=frame.captured_mono_ms,
            frame_ref=frame.frame_ref,
            source="screen_pixels",
            scene_id=self._scene.scene_id,
            player_state=player_state,
            unknown_fields=tuple(unknown),
            is_duplicate_frame=frame.is_duplicate_frame,
            capture_backend_healthy=frame.backend_healthy,
        )

    def build_candidates(
        self,
        observation: Observation,
        *,
        blocked_edges: Sequence[str] = (),
    ) -> tuple[CandidateOption, ...]:
        """Generate legal candidates from calibrated edges reachable from current visible platform."""
        blocked = set(blocked_edges)
        platform_id = observation.player_state.get("platform_id")
        options: list[CandidateOption] = []

        if isinstance(platform_id, str):
            option_letters = "abcdefgh"
            idx = 0
            for edge in self._scene.edges:
                if edge.from_platform != platform_id or edge.edge_id in blocked:
                    continue
                if idx >= len(option_letters):
                    break
                options.append(
                    CandidateOption(
                        id=option_letters[idx],
                        skill=edge.skill,
                        args={"edge_id": edge.edge_id, "key": edge.key, "target_platform": edge.to_platform},
                        description=edge.description,
                    )
                )
                idx += 1

        options.append(
            CandidateOption(
                id="wait",
                skill="wait_and_observe",
                args={},
                description="松键并等待可靠新画面",
            )
        )
        options.append(
            CandidateOption(
                id="ask",
                skill="request_review",
                args={},
                description="请求复查当前路线或标定状态",
            )
        )
        return tuple(options)


@dataclass(frozen=True)
class RegisteredRiskTemplate:
    """Registered visible warning, verification, disconnect, or modal signature."""

    name: str
    alert_kind: str  # "warning", "verification", "disconnect", "unknown_modal"
    content_sha256: Optional[str] = None
    byte_marker: Optional[bytes] = None
    evidence_region: Optional[tuple[int, int, int, int]] = None


class TemplateRiskDetector:
    """Deterministic visible-frame risk detector using reviewed templates/signatures.

    Operates strictly on visible frame bytes (no process memory or packet inspection).
    """

    def __init__(
        self,
        templates: Sequence[RegisteredRiskTemplate] = (),
        *,
        detector_version: str = "reviewed_templates_v1",
    ) -> None:
        self._templates = tuple(templates)
        self._detector_version = detector_version

    def detect(self, frame: CapturedFrame) -> tuple[VisibleAlert, ...]:
        alerts: list[VisibleAlert] = []
        raw = frame.raw_bytes
        digest = frame.content_sha256
        if digest is None and raw is not None:
            digest = hashlib.sha256(raw).hexdigest()

        for tmpl in self._templates:
            matched = False
            if tmpl.content_sha256 is not None and digest == tmpl.content_sha256:
                matched = True
            elif tmpl.byte_marker is not None and raw is not None and tmpl.byte_marker in raw:
                matched = True
            if matched:
                alerts.append(
                    VisibleAlert(
                        kind=tmpl.alert_kind,
                        detector_version=self._detector_version,
                        evidence_region=tmpl.evidence_region,
                        detail=f"Matched reviewed template: {tmpl.name}",
                    )
                )
        return tuple(alerts)
