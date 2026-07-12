"""Tests for the SolarisEngine raw trajectory adapter.

See docs/CLAUDE.md, "Raw SolarisEngine Trajectory Adapter" > Required
Tests, for the list of cases this file must cover.
"""

import json

import pytest

from maws_eval.data.loader import (
    load_pose_config,
    load_raw_trajectory,
    parse_raw_trajectory_frame,
)
from maws_eval.data.schema import CANONICAL_ACTION_ORDER


def make_entry(frame_count=0, episode_id=0, **overrides):
    entry = {
        "x": 9092.5,
        "y": 76,
        "z": -10888.5,
        "yaw": 1.471,
        "pitch": 0.196,
        "action": {
            "forward": False,
            "back": False,
            "left": False,
            "right": False,
            "jump": False,
            "sprint": False,
            "sneak": False,
            "camera": [0, 0],
            "attack": False,
            "use": False,
            "mount": False,
            "dismount": False,
            "place_block": False,
            "place_entity": False,
            "mine": False,
            "hotbar.1": False,
            "hotbar.2": False,
            "hotbar.3": False,
            "hotbar.4": False,
            "hotbar.5": False,
            "hotbar.6": False,
            "hotbar.7": False,
            "hotbar.8": False,
            "hotbar.9": False,
        },
        "inventory": {},
        "renderTime": 1783068396777,
        "physicsTime": 136401.142173,
        "worldAgeTicks": 2762,
        "isInWater": False,
        "frame_count": frame_count,
        "episode_id": episode_id,
        "relativeTimeMs": 0.0,
        "epochTime": 1783068396.777,
        "extra_info": {"seed": 42},
    }
    entry.update(overrides)
    return entry


def test_load_raw_trajectory_from_json_array(tmp_path):
    entries = [make_entry(frame_count=0), make_entry(frame_count=1)]
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(entries))

    traj = load_raw_trajectory(str(path))

    assert [f.timestep for f in traj.frames] == [0, 1]
    assert traj.episode_id == 0


def test_load_raw_trajectory_from_jsonl(tmp_path):
    entries = [make_entry(frame_count=0), make_entry(frame_count=1)]
    path = tmp_path / "trajectory.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in entries))

    traj = load_raw_trajectory(str(path))

    assert [f.timestep for f in traj.frames] == [0, 1]


def test_extracting_action_dict():
    frame = parse_raw_trajectory_frame(make_entry())

    assert frame.action.raw["forward"] is False
    assert frame.action.raw["hotbar.1"] is False
    assert frame.action.camera == (0.0, 0.0)

    vector = frame.action.to_vector()
    assert vector.shape == (len(CANONICAL_ACTION_ORDER),)


def test_extracting_pose_fields():
    frame = parse_raw_trajectory_frame(
        make_entry(), angle_unit="radian", position_type="unknown_or_player_position"
    )

    assert frame.pose.position == (9092.5, 76.0, -10888.5)
    assert frame.pose.yaw == pytest.approx(1.471)
    assert frame.pose.pitch == pytest.approx(0.196)
    assert frame.pose.angle_unit == "radian"
    assert frame.pose.position_type == "unknown_or_player_position"


def test_sorting_by_frame_count(tmp_path):
    entries = [make_entry(frame_count=2), make_entry(frame_count=0), make_entry(frame_count=1)]
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(entries))

    traj = load_raw_trajectory(str(path))

    assert [f.timestep for f in traj.frames] == [0, 1, 2]


def test_detecting_missing_frame_count():
    entry = make_entry()
    del entry["frame_count"]

    with pytest.raises(ValueError, match="frame_count"):
        parse_raw_trajectory_frame(entry)


def test_handling_missing_optional_fields():
    entry = make_entry()
    for key in (
        "inventory",
        "isInWater",
        "worldAgeTicks",
        "renderTime",
        "physicsTime",
        "epochTime",
        "extra_info",
    ):
        del entry[key]

    frame = parse_raw_trajectory_frame(entry)

    assert frame.extra == {}
    assert frame.seed is None


def test_load_pose_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("pose:\n  angle_unit: degree\n  position_type: camera_center\n")

    cfg = load_pose_config(str(config_path))

    assert cfg.angle_unit == "degree"
    assert cfg.position_type == "camera_center"
