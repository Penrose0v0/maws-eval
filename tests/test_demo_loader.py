"""Tests for the demo dataset loader in maws_eval.data.loader
(discover_demo_episodes/load_demo_episode/load_demo_dataset_config).
"""

import json

import cv2
import numpy as np
import pytest

from maws_eval.data.loader import (
    discover_demo_episodes,
    load_demo_dataset_config,
    load_demo_episode,
    load_demo_trajectory,
)


def _write_video(path, num_frames=3, size=(8, 8), fps=10):
    height, width = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for _ in range(num_frames):
        writer.write(np.zeros((height, width, 3), dtype=np.uint8))
    writer.release()


def _make_demo_dataset(tmp_path, episode_ids=("000000",)):
    gt_dir = tmp_path / "gt"
    gen_dir = tmp_path / "gen"
    gt_dir.mkdir()
    gen_dir.mkdir()

    for episode_id in episode_ids:
        _write_video(gt_dir / f"batch_0_{episode_id}_Alpha_instance_000.mp4", num_frames=10, fps=20)
        _write_video(gt_dir / f"batch_0_{episode_id}_Bravo_instance_000.mp4", num_frames=10, fps=20)
        episode_gen_dir = gen_dir / f"batch_{episode_id}"
        episode_gen_dir.mkdir()
        _write_video(episode_gen_dir / "generated.mp4", num_frames=8, size=(8, 16), fps=16)

    return str(gt_dir), str(gen_dir)


def _make_solaris_demo_dataset(tmp_path, episode_ids=("000000",)):
    gt_dir = tmp_path / "gt"
    gen_dir = tmp_path / "gen"
    gt_dir.mkdir()
    gen_dir.mkdir()

    for episode_id in episode_ids:
        _write_video(gt_dir / f"batch_0_{episode_id}_Alpha_instance_000.mp4", num_frames=10, fps=20)
        _write_video(gt_dir / f"batch_0_{episode_id}_Bravo_instance_000.mp4", num_frames=10, fps=20)
        # Solaris: flat video_{N}.mp4 (unpadded int), stacked top/bottom.
        _write_video(gen_dir / f"video_{int(episode_id)}.mp4", num_frames=6, size=(16, 8), fps=20)

    return str(gt_dir), str(gen_dir)


def test_discover_demo_episodes_finds_matching_pairs(tmp_path):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path, episode_ids=("000000", "000001"))

    episodes = discover_demo_episodes(gt_dir, gen_dir)

    assert episodes == ["000000", "000001"]


def test_discover_demo_episodes_skips_gt_without_generated(tmp_path):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path, episode_ids=("000000",))
    # Add a GT-only episode with no corresponding generated dir.
    _write_video(f"{gt_dir}/batch_0_000099_Alpha_instance_000.mp4", num_frames=10, fps=20)
    _write_video(f"{gt_dir}/batch_0_000099_Bravo_instance_000.mp4", num_frames=10, fps=20)

    episodes = discover_demo_episodes(gt_dir, gen_dir)

    assert episodes == ["000000"]


def test_load_demo_episode(tmp_path):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path)

    episode = load_demo_episode("000000", gt_dir, gen_dir)

    assert episode.episode_id == "000000"
    assert episode.gt_fps == pytest.approx(20.0, abs=1.0)
    assert episode.gen_fps == pytest.approx(16.0, abs=1.0)
    assert set(episode.gt_frames.keys()) == {"Alpha", "Bravo"}
    assert episode.gt_frames["Alpha"].shape == (10, 8, 8, 3)
    # Composite is 8x16 split into two 8x8 halves.
    assert episode.gen_frames["Alpha"].shape == (8, 8, 8, 3)
    assert episode.gen_frames["Bravo"].shape == (8, 8, 8, 3)


def test_load_demo_dataset_config(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "dataset:\n"
        "  gt_dir: /some/gt\n"
        "  generated_dir: /some/gen\n"
        "  agents: [Alpha, Bravo]\n"
    )

    config = load_demo_dataset_config(str(config_path))

    assert config.gt_dir == "/some/gt"
    assert config.generated_dir == "/some/gen"
    assert config.agents == ("Alpha", "Bravo")


def test_load_demo_dataset_config_missing_section_raises(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("metrics:\n  psnr:\n    enabled: true\n")

    with pytest.raises(ValueError, match="dataset"):
        load_demo_dataset_config(str(config_path))


def test_load_demo_dataset_config_defaults_model_to_gamma_world(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset:\n  gt_dir: /some/gt\n  generated_dir: /some/gen\n")

    config = load_demo_dataset_config(str(config_path))

    assert config.model == "gamma-world"


def test_load_demo_dataset_config_reads_model(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset:\n  gt_dir: /some/gt\n  generated_dir: /some/gen\n  model: solaris\n")

    config = load_demo_dataset_config(str(config_path))

    assert config.model == "solaris"


def test_discover_demo_episodes_with_solaris_model(tmp_path):
    gt_dir, gen_dir = _make_solaris_demo_dataset(tmp_path, episode_ids=("000000", "000001"))

    episodes = discover_demo_episodes(gt_dir, gen_dir, model="solaris")

    assert episodes == ["000000", "000001"]


def test_load_demo_episode_with_solaris_model(tmp_path):
    gt_dir, gen_dir = _make_solaris_demo_dataset(tmp_path)

    episode = load_demo_episode("000000", gt_dir, gen_dir, model="solaris")

    assert episode.gen_fps == pytest.approx(20.0, abs=1.0)
    # Composite is 16x8 (HxW), stacked top/bottom into two 8x8 halves.
    assert episode.gen_frames["Alpha"].shape == (6, 8, 8, 3)
    assert episode.gen_frames["Bravo"].shape == (6, 8, 8, 3)


def test_unknown_model_raises(tmp_path):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path)

    with pytest.raises(ValueError, match="unknown generated dataset model"):
        discover_demo_episodes(gt_dir, gen_dir, model="not-a-real-model")


def test_load_demo_trajectory(tmp_path):
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    entries = [
        {
            "x": float(i), "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0,
            "action": {"forward": False, "camera": [0, 0]},
            "frame_count": i, "episode_id": 0, "relativeTimeMs": i * 50.0,
        }
        for i in range(5)
    ]
    (gt_dir / "batch_0_000000_Alpha_instance_000.json").write_text(json.dumps(entries))

    trajectory = load_demo_trajectory(str(gt_dir), "000000", "Alpha")

    assert [f.timestep for f in trajectory.frames] == [0, 1, 2, 3, 4]
    assert trajectory.frames[2].pose.position == (2.0, 0.0, 0.0)
