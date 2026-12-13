"""Pure-vision calibrated scene perception, YAML loader, OpenCV template matcher, and risk detector."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import yaml

from game_agent_harness.capture import CapturedFrame
from game_agent_harness.contracts import CandidateOption, Observation
from game_agent_harness.risk_guard import VisibleAlert

PathLike = Union[str, Path]


class SceneConfigError(ValueError):
    """Raised when a scene calibration YAML file is invalid."""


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
    client_point: tuple[int, int] | None = None
    target_template: str | None = None


@dataclass(frozen=True)
class RegisteredRiskTemplate:
    """Registered visible warning, verification, disconnect, or modal signature."""

    name: str
    alert_kind: str  # "warning", "verification", "disconnect", "unknown_modal"
    content_sha256: Optional[str] = None
    byte_marker: Optional[bytes] = None
    image_path: Optional[str] = None
    threshold: float = 0.85
    evidence_region: Optional[tuple[int, int, int, int]] = None


@dataclass(frozen=True)
class CalibratedSceneSpec:
    """Scene specification supporting both calibrated platform edges and generic AI skills.

    - When platforms & edges are provided, candidates are built from verified edges at the current platform.
    - When platforms/edges are omitted (or current platform is unknown), falls back to default_skills
      so AI (Manager + Worker) can still choose generic short skills directly from screen pixels.
    """

    scene_id: str
    client_size: tuple[int, int]
    platforms: tuple[PlatformRegion, ...] = ()
    edges: tuple[CalibratedEdge, ...] = ()
    default_skills: tuple[CandidateOption, ...] = ()
    player_template_path: Optional[str] = None
    player_match_threshold: float = 0.80
    risk_templates: tuple[RegisteredRiskTemplate, ...] = ()

    def to_normalized(self, px: float, py: float) -> tuple[float, float]:
        w, h = self.client_size
        return px / float(w), py / float(h)

    def locate_platform(self, nx: float, ny: float) -> Optional[str]:
        for plat in self.platforms:
            if plat.contains(nx, ny):
                return plat.platform_id
        return None


def load_scene_spec_yaml(path: PathLike) -> CalibratedSceneSpec:
    """Load a reusable YAML scene calibration / generic-skill configuration."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SceneConfigError(f"Scene config not found: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise SceneConfigError(f"Scene config root must be a mapping: {file_path}")

    scene_id = raw.get("scene_id")
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise SceneConfigError("scene_id must be a non-empty string")

    client_size = raw.get("client_size", [1280, 720])
    if (
        not isinstance(client_size, list)
        or len(client_size) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in client_size)
    ):
        raise SceneConfigError("client_size must be [width, height] of positive ints")

    platforms: list[PlatformRegion] = []
    for p in raw.get("platforms", []):
        platforms.append(
            PlatformRegion(
                platform_id=str(p["platform_id"]),
                x_min=float(p["x_min"]),
                y_min=float(p["y_min"]),
                x_max=float(p["x_max"]),
                y_max=float(p["y_max"]),
            )
        )

    edges: list[CalibratedEdge] = []
    for e in raw.get("edges", []):
        point = e.get("client_point")
        if e.get("skill") == "click_left":
            if (not isinstance(point, list) or len(point) != 2
                    or any(type(v) is not int or not 0 <= v < size for v, size in zip(point, client_size))
                    or not isinstance(e.get("target_template"), str) or not e["target_template"].strip()):
                raise SceneConfigError("click_left requires an in-bounds client_point and target_template")
        elif point is not None:
            raise SceneConfigError("Only click_left accepts client_point")
        edges.append(
            CalibratedEdge(
                edge_id=str(e["edge_id"]),
                from_platform=str(e["from_platform"]),
                to_platform=str(e["to_platform"]),
                skill=str(e.get("skill", "traverse_edge")),
                key="" if point is not None else str(e["key"]),
                client_point=tuple(point) if point is not None else None,
                target_template=e.get("target_template"),
                description=str(e["description"]),
            )
        )

    default_skills: list[CandidateOption] = []
    for s in raw.get("default_skills", []):
        default_skills.append(CandidateOption.from_dict(s))

    risk_templates: list[RegisteredRiskTemplate] = []
    for rt in raw.get("risk_templates", []):
        region = rt.get("evidence_region")
        region_tuple = tuple(int(v) for v in region) if isinstance(region, list) and len(region) == 4 else None
        risk_templates.append(
            RegisteredRiskTemplate(
                name=str(rt["name"]),
                alert_kind=str(rt["alert_kind"]),
                content_sha256=rt.get("content_sha256"),
                image_path=rt.get("image_path"),
                threshold=float(rt.get("threshold", 0.85)),
                evidence_region=region_tuple,  # type: ignore[arg-type]
            )
        )

    return CalibratedSceneSpec(
        scene_id=scene_id.strip(),
        client_size=(client_size[0], client_size[1]),
        platforms=tuple(platforms),
        edges=tuple(edges),
        default_skills=tuple(default_skills),
        player_template_path=raw.get("player_template_path"),
        player_match_threshold=float(raw.get("player_match_threshold", 0.80)),
        risk_templates=tuple(risk_templates),
    )


# Match result: (center_x, center_y, score, bbox(x1, y1, x2, y2)) or None
TemplateMatchResult = Optional[tuple[float, float, float, tuple[int, int, int, int]]]
TemplateMatchFn = Callable[[bytes, Path, float], TemplateMatchResult]


def _default_opencv_template_match(
    frame_bytes: bytes,
    template_path: Path,
    threshold: float,
) -> TemplateMatchResult:
    """Locate a template image inside encoded frame bytes via OpenCV TM_CCOEFF_NORMED."""
    if not template_path.is_file():
        return None
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return None

    frame_arr = np.frombuffer(frame_bytes, dtype=np.uint8)
    img = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
    tmpl = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    if img is None or tmpl is None:
        return None
    ih, iw = img.shape[:2]
    th, tw = tmpl.shape[:2]
    if th > ih or tw > iw:
        return None

    res = cv2.matchTemplate(img, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < threshold:
        return None
    x1, y1 = int(max_loc[0]), int(max_loc[1])
    x2, y2 = x1 + int(tw), y1 + int(th)
    cx = x1 + tw / 2.0
    cy = y1 + th / 2.0
    return (cx, cy, float(max_val), (x1, y1, x2, y2))


class OpenCVTemplateLocator:
    """Generic pixel-based template locator (OpenCV when installed; injectable fn in tests)."""

    def __init__(
        self,
        *,
        template_root: Optional[Path] = None,
        match_fn: Optional[TemplateMatchFn] = None,
    ) -> None:
        self._template_root = template_root
        self._match_fn = match_fn or _default_opencv_template_match

    def _resolve(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute() or self._template_root is None:
            return p
        return self._template_root / p

    def locate(
        self,
        frame: CapturedFrame,
        template_path: str,
        *,
        threshold: float = 0.80,
    ) -> TemplateMatchResult:
        if frame.raw_bytes is None:
            return None
        return self._match_fn(frame.raw_bytes, self._resolve(template_path), threshold)


class ScenePerception:
    """Pure-vision state estimator and legal candidate builder.

    Supports automatic pixel template player localization (via OpenCVTemplateLocator)
    and gracefully falls back to scene.default_skills when platform calibration is absent.
    """

    def __init__(
        self,
        scene: CalibratedSceneSpec,
        *,
        locator: Optional[OpenCVTemplateLocator] = None,
    ) -> None:
        self._scene = scene
        self._locator = locator
        self._last_pos: Optional[tuple[float, float, int]] = None

    def estimate_observation(
        self,
        frame: CapturedFrame,
        *,
        session_id: str,
        detected_player_px: Optional[tuple[float, float]] = None,
    ) -> Observation:
        """Convert a CapturedFrame into an Observation, using template matching if configured."""
        unknown: list[str] = []
        player_state: dict[str, Any] = {}

        px_pos = detected_player_px
        if (
            px_pos is None
            and self._locator is not None
            and self._scene.player_template_path is not None
        ):
            match = self._locator.locate(
                frame,
                self._scene.player_template_path,
                threshold=self._scene.player_match_threshold,
            )
            if match is not None:
                px_pos = (match[0], match[1])
                player_state["match_score"] = round(match[2], 4)

        if px_pos is None:
            unknown.extend(["player_pos", "platform_id", "velocity"])
        else:
            nx, ny = self._scene.to_normalized(px_pos[0], px_pos[1])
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
        """Generate legal candidates from calibrated edges or fallback generic skills."""
        blocked = set(blocked_edges)
        platform_id = observation.player_state.get("platform_id")
        options: list[CandidateOption] = []

        if isinstance(platform_id, str) and self._scene.edges:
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
                        args={"edge_id": edge.edge_id, "target_platform": edge.to_platform,
                              **({"client_point": list(edge.client_point)} if edge.client_point is not None
                                 else {"key": edge.key})},
                        description=edge.description,
                    )
                )
                idx += 1

        # If no platform-calibrated edges apply, use scene's generic AI skill candidates.
        if not options and self._scene.default_skills:
            options.extend(self._scene.default_skills)

        existing_ids = {opt.id for opt in options}
        if "wait" not in existing_ids:
            options.append(
                CandidateOption(
                    id="wait",
                    skill="wait_and_observe",
                    args={},
                    description="松键并等待可靠新画面",
                )
            )
        if "request_review" not in existing_ids:
            options.append(
                CandidateOption(
                    id="request_review",
                    skill="request_review",
                    args={},
                    description="报告路线或标定问题",
                )
            )
        return tuple(options)


class TemplateRiskDetector:
    """Deterministic visible-frame risk detector using reviewed hashes, byte markers, or image templates.

    Operates strictly on visible frame bytes (no process memory or packet inspection).
    """

    def __init__(
        self,
        templates: Sequence[RegisteredRiskTemplate] = (),
        *,
        detector_version: str = "reviewed_templates_v1",
        locator: Optional[OpenCVTemplateLocator] = None,
    ) -> None:
        self._templates = tuple(templates)
        self._detector_version = detector_version
        self._locator = locator

    def detect(self, frame: CapturedFrame) -> tuple[VisibleAlert, ...]:
        alerts: list[VisibleAlert] = []
        raw = frame.raw_bytes
        digest = frame.content_sha256
        if digest is None and raw is not None:
            digest = hashlib.sha256(raw).hexdigest()

        for tmpl in self._templates:
            matched = False
            region = tmpl.evidence_region
            if tmpl.content_sha256 is not None and digest == tmpl.content_sha256:
                matched = True
            elif tmpl.byte_marker is not None and raw is not None and tmpl.byte_marker in raw:
                matched = True
            elif tmpl.image_path is not None and self._locator is not None:
                res = self._locator.locate(frame, tmpl.image_path, threshold=tmpl.threshold)
                if res is not None:
                    matched = True
                    region = region or res[3]
            if matched:
                alerts.append(
                    VisibleAlert(
                        kind=tmpl.alert_kind,
                        detector_version=self._detector_version,
                        evidence_region=region,
                        detail=f"Matched reviewed template: {tmpl.name}",
                    )
                )
        return tuple(alerts)
