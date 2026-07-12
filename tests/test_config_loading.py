"""Tests for metrics config loading (priority step 2, see docs/CLAUDE.md)."""

from pathlib import Path

from maws_eval.data.loader import load_camera_config
from maws_eval.metrics.aggregate import load_metrics_config

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "metrics" / "default.yaml"


def test_load_default_config():
    config = load_metrics_config(str(DEFAULT_CONFIG_PATH))

    assert config.psnr.enabled is True
    assert config.ssim.enabled is True
    assert config.lpips.enabled is False
    assert config.fvd.enabled is False

    assert config.intra_agent_rpe.enabled is False
    assert config.intra_agent_rpe.temporal_offsets == [1, 2, 4, 8]
    assert config.intra_agent_rpe.max_features == 2000
    assert config.intra_agent_rpe.max_matches == 500
    assert config.intra_agent_rpe.min_matches == 30
    assert config.intra_agent_rpe.min_valid_matches == 20
    assert config.intra_agent_rpe.max_reprojection_error_px == 50.0

    assert config.inter_agent_rpe.enabled is False
    assert not hasattr(config.inter_agent_rpe, "temporal_offsets")
    assert config.inter_agent_rpe.max_features == 2000


def test_load_metrics_config_missing_metrics_section(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("pose:\n  angle_unit: radian\n")

    config = load_metrics_config(str(config_path))

    assert config.psnr.enabled is True
    assert config.ssim.enabled is True
    assert config.lpips.enabled is False
    assert config.intra_agent_rpe.temporal_offsets == [1, 2, 4, 8]


def test_load_metrics_config_partial_override(tmp_path):
    config_path = tmp_path / "partial.yaml"
    config_path.write_text(
        "metrics:\n"
        "  lpips:\n"
        "    enabled: true\n"
        "  intra_agent_rpe:\n"
        "    enabled: true\n"
        "    temporal_offsets: [1, 2]\n"
    )

    config = load_metrics_config(str(config_path))

    assert config.psnr.enabled is True
    assert config.lpips.enabled is True
    assert config.intra_agent_rpe.enabled is True
    assert config.intra_agent_rpe.temporal_offsets == [1, 2]
    assert config.intra_agent_rpe.max_features == 2000


def test_load_camera_config_defaults(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("pose:\n  angle_unit: radian\n")

    config = load_camera_config(str(config_path))

    assert config.fov_degrees == 70.0
    assert config.fov_axis == "vertical"


def test_load_camera_config_reads_values(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("camera:\n  fov_degrees: 90.0\n  fov_axis: horizontal\n")

    config = load_camera_config(str(config_path))

    assert config.fov_degrees == 90.0
    assert config.fov_axis == "horizontal"
