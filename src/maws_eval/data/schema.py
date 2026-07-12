"""Lightweight data classes for the evaluation pipeline.

These describe the in-memory shape of episodes, trajectories, and
sequences without assuming a final on-disk dataset layout. Loading code
(data/loader.py) is responsible for populating these from whatever
format is eventually finalized.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class CameraPose:
    """Camera-to-world pose, per docs/RPE_SPEC.md convention."""

    matrix: np.ndarray  # shape [4, 4], T_c2w


@dataclass
class ActionSequence:
    """Per-timestep agent actions. Exact action format is not finalized."""

    actions: Any
    timesteps: Optional[Sequence[int]] = None


@dataclass
class FrameSequence:
    """A sequence of RGB frames."""

    frames: np.ndarray  # shape [T, H, W, C]
    timesteps: Optional[Sequence[int]] = None


@dataclass
class AgentTrajectory:
    """Ground-truth data for a single agent within an episode."""

    agent_id: str
    frames: FrameSequence
    actions: Optional[ActionSequence] = None
    intrinsics: Optional[CameraIntrinsics] = None
    poses: Optional[Sequence[CameraPose]] = None


@dataclass
class GeneratedSequence:
    """Generated frames for a single agent, produced by a compared model.

    `frames` is always a single-agent sequence. Some models (e.g.
    gamma-world) export a side-by-side composite video containing both
    agents; splitting that into per-agent frames is a video_io/loader
    concern and must happen before a GeneratedSequence is constructed.
    """

    agent_id: str
    frames: FrameSequence
    source_model: str  # e.g. "solaris" or "gamma-world"


@dataclass
class Episode:
    """A synchronized multi-agent episode: ground truth plus generated data."""

    episode_id: str
    agents: Dict[str, AgentTrajectory]
    generated: Optional[Dict[str, GeneratedSequence]] = None


# Canonical field order for vectorizing a raw SolarisEngine action dict,
# per docs/CLAUDE.md ("Raw SolarisEngine Trajectory Adapter" > Action
# Parsing). `camera` is excluded here since it is a separate 2D delta.
CANONICAL_ACTION_ORDER: Tuple[str, ...] = (
    "forward",
    "back",
    "left",
    "right",
    "jump",
    "sprint",
    "sneak",
    "attack",
    "use",
    "mount",
    "dismount",
    "place_block",
    "place_entity",
    "mine",
    "hotbar.1",
    "hotbar.2",
    "hotbar.3",
    "hotbar.4",
    "hotbar.5",
    "hotbar.6",
    "hotbar.7",
    "hotbar.8",
    "hotbar.9",
)


@dataclass
class RawAction:
    """A raw SolarisEngine per-frame action dict, kept as-is.

    Not converted to a fixed-length vector by default (see docs/CLAUDE.md);
    use `to_vector()` when a model-specific adapter explicitly needs one.
    """

    raw: Dict[str, Any]

    @property
    def camera(self) -> Tuple[float, float]:
        cam = self.raw.get("camera", (0.0, 0.0))
        return float(cam[0]), float(cam[1])

    def to_vector(self) -> np.ndarray:
        return np.array(
            [float(self.raw.get(key, False)) for key in CANONICAL_ACTION_ORDER],
            dtype=np.float32,
        )


@dataclass
class RawPose:
    """A raw SolarisEngine per-frame pose.

    `position` is the best-available `[x, y, z]`, not assumed to be an
    exact camera-center coordinate unless `position_type` says so.
    """

    position: Tuple[float, float, float]
    yaw: float
    pitch: float
    angle_unit: str = "radian"
    position_type: str = "unknown_or_player_position"


@dataclass
class RawTrajectoryFrame:
    """One parsed frame from a raw SolarisEngine trajectory export."""

    timestep: int
    pose: RawPose
    action: RawAction
    relative_time_ms: float
    episode_id: Any
    seed: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    raw_entry: Optional[Dict[str, Any]] = None


@dataclass
class ParsedTrajectory:
    """A raw SolarisEngine trajectory, sorted by timestep."""

    episode_id: Any
    frames: List[RawTrajectoryFrame]


@dataclass
class PoseConfig:
    """Minimal config controlling how raw poses are interpreted."""

    angle_unit: str = "radian"
    position_type: str = "unknown_or_player_position"


@dataclass
class CameraConfig:
    """Minimal config for the camera model used by RPE.

    Default is Minecraft's own default FOV (70 degrees, vertical) --
    see docs/CLAUDE.md discussion; not per-episode calibrated.
    """

    fov_degrees: float = 70.0
    fov_axis: str = "vertical"


@dataclass
class MetricToggle:
    """Config for a metric with no parameters beyond on/off."""

    enabled: bool = False


@dataclass
class RpeConfig:
    """Shared RPE parameters, per docs/RPE_SPEC.md."""

    enabled: bool = False
    max_features: int = 2000
    max_matches: int = 500
    min_matches: int = 30
    min_valid_matches: int = 20
    max_reprojection_error_px: float = 50.0


@dataclass
class IntraAgentRpeConfig(RpeConfig):
    """Intra-agent RPE also samples pairs at fixed temporal offsets."""

    temporal_offsets: Sequence[int] = field(default_factory=lambda: [1, 2, 4, 8])


@dataclass
class MetricsConfig:
    """Structured view of the `metrics:` section of a metrics config YAML."""

    psnr: MetricToggle = field(default_factory=lambda: MetricToggle(enabled=True))
    ssim: MetricToggle = field(default_factory=lambda: MetricToggle(enabled=True))
    lpips: MetricToggle = field(default_factory=MetricToggle)
    fvd: MetricToggle = field(default_factory=MetricToggle)
    intra_agent_rpe: IntraAgentRpeConfig = field(default_factory=IntraAgentRpeConfig)
    inter_agent_rpe: RpeConfig = field(default_factory=RpeConfig)
