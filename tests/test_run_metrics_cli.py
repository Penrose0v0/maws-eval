"""End-to-end test for the maws_eval.cli.run_metrics CLI.

Uses only psnr/ssim (no lpips/fvd) so this test doesn't need the
optional heavy extras or network access.
"""

import json

import cv2
import numpy as np

from maws_eval.cli.run_metrics import main
from maws_eval.data.video_io import load_video_frames


def _write_video(path, num_frames=6, size=(8, 8), fps=10):
    height, width = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rng = np.random.RandomState(0)
    for _ in range(num_frames):
        writer.write(rng.randint(0, 256, size=(height, width, 3), dtype=np.uint8))
    writer.release()


def _make_demo_dataset(tmp_path, episode_ids=("000000", "000001")):
    gt_dir = tmp_path / "gt"
    gen_dir = tmp_path / "gen"
    gt_dir.mkdir()
    gen_dir.mkdir()

    for episode_id in episode_ids:
        _write_video(gt_dir / f"batch_0_{episode_id}_Alpha_instance_000.mp4", fps=20)
        _write_video(gt_dir / f"batch_0_{episode_id}_Bravo_instance_000.mp4", fps=20)
        episode_gen_dir = gen_dir / f"batch_{episode_id}"
        episode_gen_dir.mkdir()
        _write_video(episode_gen_dir / "generated.mp4", num_frames=4, size=(8, 16), fps=16)

    return str(gt_dir), str(gen_dir)


def test_run_metrics_cli_end_to_end(tmp_path, capsys):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"dataset:\n"
        f"  gt_dir: {gt_dir}\n"
        f"  generated_dir: {gen_dir}\n"
        f"  agents: [Alpha, Bravo]\n"
        f"metrics:\n"
        f"  psnr:\n    enabled: true\n"
        f"  ssim:\n    enabled: true\n"
        f"  lpips:\n    enabled: false\n"
        f"  fvd:\n    enabled: false\n"
    )
    output_path = tmp_path / "results" / "metrics.json"

    exit_code = main(["--config", str(config_path), "--output", str(output_path)])

    assert exit_code == 0

    captured = capsys.readouterr()
    assert "OVERALL" in captured.out
    assert "psnr" in captured.out
    assert "ssim" in captured.out

    with open(output_path) as f:
        results = json.load(f)

    assert results["episodes"] == ["000000", "000001"]
    assert len(results["per_episode"]) == 4  # 2 episodes x 2 agents
    assert results["overall"]["psnr"] is not None
    assert results["overall"]["ssim"] is not None
    assert results["overall"]["lpips"] is None
    assert results["fvd"] is None


def test_run_metrics_cli_save_comparisons(tmp_path):
    gt_dir, gen_dir = _make_demo_dataset(tmp_path, episode_ids=("000000",))

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"dataset:\n"
        f"  gt_dir: {gt_dir}\n"
        f"  generated_dir: {gen_dir}\n"
        f"  agents: [Alpha, Bravo]\n"
        f"metrics:\n"
        f"  psnr:\n    enabled: true\n"
        f"  ssim:\n    enabled: false\n"
        f"  lpips:\n    enabled: false\n"
        f"  fvd:\n    enabled: false\n"
    )
    output_path = tmp_path / "results" / "metrics.json"
    comparisons_dir = tmp_path / "comparisons"

    exit_code = main(
        [
            "--config", str(config_path),
            "--output", str(output_path),
            "--save-comparisons", str(comparisons_dir),
        ]
    )

    assert exit_code == 0

    comparison_path = comparisons_dir / "000000_comparison.mp4"
    assert comparison_path.exists()
    frames = load_video_frames(str(comparison_path))
    # gen frames are 8x8 (HxW) per agent -> 2x2 grid is double width and height.
    assert frames.shape[1:] == (16, 16, 3)


def _write_frames(path, frames_rgb, fps=20):
    height, width = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames_rgb:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def _write_trajectory_json(path, num_frames, x_offset=0.0, episode_id=0):
    entries = [
        {
            "x": i * 0.3 + x_offset, "y": 0.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0,
            "action": {"forward": False, "camera": [0, 0]},
            "frame_count": i, "episode_id": episode_id, "relativeTimeMs": i * 50.0,
        }
        for i in range(num_frames)
    ]
    path.write_text(json.dumps(entries))


def _make_rpe_demo_dataset(tmp_path, num_frames=5, size=128):
    # Reusing one textured frame everywhere means ORB reliably self-matches
    # (validated in tests/test_rpe.py), so with distinct, non-degenerate
    # camera poses per timestep/agent, triangulation is exact -- a real
    # end-to-end RPE check, not just a "doesn't crash" smoke test.
    rng = np.random.RandomState(7)
    texture = rng.randint(0, 256, size=(size, size, 3), dtype=np.uint8)
    composite = np.concatenate([texture, texture], axis=1)  # Alpha | Bravo, same content

    gt_dir = tmp_path / "gt"
    gen_dir = tmp_path / "gen"
    gt_dir.mkdir()
    gen_dir.mkdir()

    _write_frames(gt_dir / "batch_0_000000_Alpha_instance_000.mp4", [texture] * num_frames, fps=20)
    _write_frames(gt_dir / "batch_0_000000_Bravo_instance_000.mp4", [texture] * num_frames, fps=20)
    _write_trajectory_json(gt_dir / "batch_0_000000_Alpha_instance_000.json", num_frames, x_offset=0.0)
    _write_trajectory_json(gt_dir / "batch_0_000000_Bravo_instance_000.json", num_frames, x_offset=1.0)

    episode_gen_dir = gen_dir / "batch_000000"
    episode_gen_dir.mkdir()
    _write_frames(episode_gen_dir / "generated.mp4", [composite] * num_frames, fps=20)

    return str(gt_dir), str(gen_dir)


def test_run_metrics_cli_with_rpe(tmp_path, capsys):
    gt_dir, gen_dir = _make_rpe_demo_dataset(tmp_path)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"dataset:\n"
        f"  gt_dir: {gt_dir}\n"
        f"  generated_dir: {gen_dir}\n"
        f"  agents: [Alpha, Bravo]\n"
        f"camera:\n"
        f"  fov_degrees: 70.0\n"
        f"  fov_axis: vertical\n"
        f"metrics:\n"
        f"  psnr:\n    enabled: false\n"
        f"  ssim:\n    enabled: false\n"
        f"  lpips:\n    enabled: false\n"
        f"  fvd:\n    enabled: false\n"
        f"  intra_agent_rpe:\n"
        f"    enabled: true\n"
        f"    temporal_offsets: [1]\n"
        f"    max_features: 2000\n"
        f"    max_matches: 500\n"
        f"    min_matches: 30\n"
        f"    min_valid_matches: 20\n"
        f"    max_reprojection_error_px: 50.0\n"
        f"  inter_agent_rpe:\n"
        f"    enabled: true\n"
        f"    max_features: 2000\n"
        f"    max_matches: 500\n"
        f"    min_matches: 30\n"
        f"    min_valid_matches: 20\n"
        f"    max_reprojection_error_px: 50.0\n"
    )
    output_path = tmp_path / "results" / "metrics.json"

    exit_code = main(["--config", str(config_path), "--output", str(output_path)])

    assert exit_code == 0

    captured = capsys.readouterr()
    assert "intra_rpe_px" in captured.out
    assert "inter-agent RPE" in captured.out

    with open(output_path) as f:
        results = json.load(f)

    intra_overall = results["overall"]["intra_agent_rpe"]
    assert intra_overall is not None
    assert intra_overall["num_valid_pairs"] > 0
    assert intra_overall["mean_rpe_px"] < 1.0

    inter_overall = results["inter_agent_rpe"]["overall"]
    assert inter_overall is not None
    assert inter_overall["num_valid_pairs"] > 0
    assert inter_overall["mean_rpe_px"] < 1.0
