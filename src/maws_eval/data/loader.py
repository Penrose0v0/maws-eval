"""Dataset loading interfaces.

Loads Episode / AgentTrajectory / GeneratedSequence objects (see
data/schema.py) from disk. The on-disk layout is not finalized, so the
generic Episode-level loader is still a TODO (priority step 2-3, see
docs/CLAUDE.md).

This module currently implements the SolarisEngine raw trajectory
adapter (see docs/CLAUDE.md, "Raw SolarisEngine Trajectory Adapter"),
which parses a single per-frame trajectory export (JSON array or JSONL)
into ParsedTrajectory / RawTrajectoryFrame objects.

It also implements a temporary DEMO video loader
(`discover_demo_episodes`/`load_demo_episode`) hard-wired to this
environment's solaris-new2 ground-truth directory layout, per
docs/CLAUDE.md's explicit allowance for "a simple temporary layout for
testing" until the final dataset format is decided. Do not treat these
file-naming conventions as final.

Generated-video location/layout differs per compared model (gamma-world
vs Solaris -- see data/video_io.py's module docstring for each format),
so that part is a swappable `GENERATED_DATASET_ADAPTERS` registry keyed
by model name, not a single hard-coded assumption.

Note: "Solaris" (NYU VisionX, one of the two compared models) and
"solaris-new2"/SolarisEngine (the ground-truth Minecraft data collector)
share a name by coincidence -- they are not the same thing.
"""

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from maws_eval.data.schema import (
    CameraConfig,
    ParsedTrajectory,
    PoseConfig,
    RawAction,
    RawPose,
    RawTrajectoryFrame,
)
from maws_eval.data.video_io import get_video_fps, load_video_frames, split_side_by_side, split_stacked

_REQUIRED_FRAME_FIELDS = (
    "frame_count",
    "x",
    "y",
    "z",
    "yaw",
    "pitch",
    "action",
    "relativeTimeMs",
    "episode_id",
)

_OPTIONAL_EXTRA_FIELDS = (
    "inventory",
    "isInWater",
    "worldAgeTicks",
    "renderTime",
    "physicsTime",
    "epochTime",
)


def load_pose_config(path: str) -> PoseConfig:
    """Load the `pose:` section of a metrics config YAML file."""
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f) or {}
    pose_cfg = raw_config.get("pose") or {}
    return PoseConfig(
        angle_unit=pose_cfg.get("angle_unit", "radian"),
        position_type=pose_cfg.get("position_type", "unknown_or_player_position"),
    )


def load_camera_config(path: str) -> CameraConfig:
    """Load the `camera:` section of a metrics config YAML file."""
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f) or {}
    camera_cfg = raw_config.get("camera") or {}
    return CameraConfig(
        fov_degrees=camera_cfg.get("fov_degrees", 70.0),
        fov_axis=camera_cfg.get("fov_axis", "vertical"),
    )


def _read_raw_trajectory_entries(path: str) -> List[Dict[str, Any]]:
    """Read a raw SolarisEngine trajectory file as a list of frame dicts.

    Supports both a JSON array of frame objects and JSONL (one JSON
    object per line).
    """
    with open(path, "r") as f:
        content = f.read()

    stripped = content.strip()
    if not stripped:
        return []

    if stripped[0] == "[":
        entries = json.loads(stripped)
        if not isinstance(entries, list):
            raise ValueError(
                f"expected a JSON array of frame objects in {path!r}, "
                f"got {type(entries).__name__}"
            )
        return entries

    entries = []
    for line_num, line in enumerate(stripped.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON on line {line_num} of {path!r}: {e}") from e
    return entries


def parse_raw_trajectory_frame(
    entry: Dict[str, Any],
    angle_unit: str = "radian",
    position_type: str = "unknown_or_player_position",
) -> RawTrajectoryFrame:
    """Parse one raw SolarisEngine frame entry into a RawTrajectoryFrame.

    See docs/CLAUDE.md, "Raw SolarisEngine Trajectory Adapter" for the
    field mapping and pose/action assumptions.
    """
    missing = [name for name in _REQUIRED_FRAME_FIELDS if name not in entry]
    if missing:
        raise ValueError(
            f"raw trajectory frame entry is missing required field(s) "
            f"{missing}: {entry!r}"
        )

    pose = RawPose(
        position=(float(entry["x"]), float(entry["y"]), float(entry["z"])),
        yaw=float(entry["yaw"]),
        pitch=float(entry["pitch"]),
        angle_unit=angle_unit,
        position_type=position_type,
    )
    action = RawAction(raw=dict(entry["action"]))
    extra_info = entry.get("extra_info") or {}
    extra = {key: entry[key] for key in _OPTIONAL_EXTRA_FIELDS if key in entry}

    return RawTrajectoryFrame(
        timestep=int(entry["frame_count"]),
        pose=pose,
        action=action,
        relative_time_ms=float(entry["relativeTimeMs"]),
        episode_id=entry["episode_id"],
        seed=extra_info.get("seed"),
        extra=extra,
        raw_entry=entry,
    )


def load_raw_trajectory(
    path: str,
    angle_unit: str = "radian",
    position_type: str = "unknown_or_player_position",
) -> ParsedTrajectory:
    """Load a raw SolarisEngine trajectory file into a ParsedTrajectory.

    Frames are sorted by timestep (`frame_count`).
    """
    raw_entries = _read_raw_trajectory_entries(path)
    frames = [
        parse_raw_trajectory_frame(entry, angle_unit=angle_unit, position_type=position_type)
        for entry in raw_entries
    ]
    frames.sort(key=lambda frame: frame.timestep)
    episode_id = frames[0].episode_id if frames else None
    return ParsedTrajectory(episode_id=episode_id, frames=frames)


_DEMO_GT_FILENAME_RE = re.compile(r"batch_0_(\d+)_([^_]+)_instance_000\.mp4$")


@dataclass
class GeneratedDatasetAdapter:
    """Per-model convention for a generated video's path and composite layout.

    `path_for_episode(generated_dir, episode_id) -> path` and
    `split(frames, num_splits) -> per-agent frame arrays`.
    """

    name: str
    path_for_episode: Callable[[str, str], str]
    split: Callable[..., Tuple[np.ndarray, ...]]


def _gamma_world_generated_path(generated_dir: str, episode_id: str) -> str:
    return os.path.join(generated_dir, f"batch_{episode_id}", "generated.mp4")


def _solaris_generated_path(generated_dir: str, episode_id: str) -> str:
    return os.path.join(generated_dir, f"video_{int(episode_id)}.mp4")


GENERATED_DATASET_ADAPTERS: Dict[str, GeneratedDatasetAdapter] = {
    "gamma-world": GeneratedDatasetAdapter(
        name="gamma-world", path_for_episode=_gamma_world_generated_path, split=split_side_by_side
    ),
    "solaris": GeneratedDatasetAdapter(
        name="solaris", path_for_episode=_solaris_generated_path, split=split_stacked
    ),
}


def _get_generated_dataset_adapter(model: str) -> GeneratedDatasetAdapter:
    try:
        return GENERATED_DATASET_ADAPTERS[model]
    except KeyError:
        raise ValueError(
            f"unknown generated dataset model {model!r}; known models: "
            f"{sorted(GENERATED_DATASET_ADAPTERS)}"
        ) from None


@dataclass
class DemoDatasetConfig:
    """The `dataset:` section of a demo metrics config YAML."""

    gt_dir: str
    generated_dir: str
    agents: Sequence[str] = ("Alpha", "Bravo")
    model: str = "gamma-world"


def load_demo_dataset_config(path: str) -> DemoDatasetConfig:
    """Load the `dataset:` section of a demo metrics config YAML file."""
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f) or {}
    dataset_cfg = raw_config.get("dataset") or {}
    if "gt_dir" not in dataset_cfg or "generated_dir" not in dataset_cfg:
        raise ValueError(
            f"config {path!r} has no `dataset: {{gt_dir, generated_dir}}` section "
            "(required by the demo run_metrics CLI)"
        )
    return DemoDatasetConfig(
        gt_dir=dataset_cfg["gt_dir"],
        generated_dir=dataset_cfg["generated_dir"],
        agents=tuple(dataset_cfg.get("agents", ("Alpha", "Bravo"))),
        model=dataset_cfg.get("model", "gamma-world"),
    )


@dataclass
class DemoEpisode:
    """One episode's worth of ground-truth + generated frames (demo layout)."""

    episode_id: str
    gt_fps: float
    gen_fps: float
    gt_frames: Dict[str, np.ndarray]
    gen_frames: Dict[str, np.ndarray]


def discover_demo_episodes(
    gt_dir: str,
    generated_dir: str,
    agents: Sequence[str] = ("Alpha", "Bravo"),
    model: str = "gamma-world",
) -> List[str]:
    """Find episode ids present in both the demo gt_dir and generated_dir."""
    adapter = _get_generated_dataset_adapter(model)
    first_agent = agents[0]
    pattern = os.path.join(gt_dir, f"batch_0_*_{first_agent}_instance_000.mp4")

    episode_ids = []
    for path in sorted(glob.glob(pattern)):
        match = _DEMO_GT_FILENAME_RE.search(path)
        if not match:
            continue
        episode_id = match.group(1)
        if os.path.exists(adapter.path_for_episode(generated_dir, episode_id)):
            episode_ids.append(episode_id)
    return episode_ids


def load_demo_episode(
    episode_id: str,
    gt_dir: str,
    generated_dir: str,
    agents: Sequence[str] = ("Alpha", "Bravo"),
    model: str = "gamma-world",
) -> DemoEpisode:
    """Load one episode's ground-truth (per-agent mp4) and generated
    (composite mp4, model-specific layout) videos from the demo dataset."""
    adapter = _get_generated_dataset_adapter(model)
    gt_paths = {
        agent: os.path.join(gt_dir, f"batch_0_{episode_id}_{agent}_instance_000.mp4") for agent in agents
    }
    gen_path = adapter.path_for_episode(generated_dir, episode_id)

    gt_frames = {agent: load_video_frames(path) for agent, path in gt_paths.items()}
    gen_frames = dict(zip(agents, adapter.split(load_video_frames(gen_path), num_splits=len(agents))))

    return DemoEpisode(
        episode_id=episode_id,
        gt_fps=get_video_fps(gt_paths[agents[0]]),
        gen_fps=get_video_fps(gen_path),
        gt_frames=gt_frames,
        gen_frames=gen_frames,
    )


def load_demo_trajectory(
    gt_dir: str,
    episode_id: str,
    agent: str,
    pose_config: Optional[PoseConfig] = None,
) -> ParsedTrajectory:
    """Load the raw SolarisEngine trajectory JSON for one demo-layout episode/agent.

    Used to get known camera poses for RPE (see geometry/camera.py's
    trajectory_to_camera_poses).
    """
    pose_config = pose_config or PoseConfig()
    path = os.path.join(gt_dir, f"batch_0_{episode_id}_{agent}_instance_000.json")
    return load_raw_trajectory(path, angle_unit=pose_config.angle_unit, position_type=pose_config.position_type)
