"""Aggregation utilities shared across metrics (mean/std/median
summaries, valid-pair-ratio bookkeeping for RPE, etc).

TODO(priority step 7, see docs/CLAUDE.md): implement generic
aggregation helpers used by the run_metrics CLI and per-metric modules.

This module currently implements config loading for the `metrics:`
section of a metrics config YAML (priority step 2, see docs/CLAUDE.md).
"""

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import yaml

from maws_eval.data.schema import (
    IntraAgentRpeConfig,
    MetricsConfig,
    MetricToggle,
    RpeConfig,
)


@dataclass
class FrameMetricResult:
    """Per-frame image-similarity metric summary (PSNR/SSIM shape)."""

    mean: float
    std: float
    per_frame: List[float]
    num_frames: int


def aggregate_frame_metric_results(results: List[FrameMetricResult]) -> FrameMetricResult:
    """Pool several FrameMetricResults (e.g. one per episode/agent) into one summary.

    Pools all underlying per-frame values together (so each frame counts
    equally, not each episode), matching the same mean/std/per_frame/
    num_frames shape as a single compute_psnr/ssim/lpips call.
    """
    all_per_frame: List[float] = []
    for result in results:
        all_per_frame.extend(result.per_frame)

    per_frame_arr = np.array(all_per_frame, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mean = float(np.mean(per_frame_arr))
        std = float(np.std(per_frame_arr))

    return FrameMetricResult(
        mean=mean,
        std=std,
        per_frame=all_per_frame,
        num_frames=len(all_per_frame),
    )


def validate_matching_shapes(gt_video: np.ndarray, gen_video: np.ndarray) -> None:
    """Raise if two frame arrays don't have identical shape.

    PSNR/SSIM compare frames pairwise, so callers must align/resize/
    resample gt_video and gen_video to a common [T, H, W, C] shape
    before computing a metric (see data/video_io.py).
    """
    if gt_video.shape != gen_video.shape:
        raise ValueError(
            f"gt_video shape {gt_video.shape} does not match gen_video shape "
            f"{gen_video.shape}; align/resize/resample frames before computing "
            "this metric"
        )

_RPE_FIELDS = (
    "max_features",
    "max_matches",
    "min_matches",
    "min_valid_matches",
    "max_reprojection_error_px",
)


def _load_toggle(section: Dict[str, Any], default_enabled: bool) -> MetricToggle:
    return MetricToggle(enabled=section.get("enabled", default_enabled))


def _load_rpe_config(section: Dict[str, Any]) -> RpeConfig:
    kwargs = {"enabled": section.get("enabled", False)}
    for name in _RPE_FIELDS:
        if name in section:
            kwargs[name] = section[name]
    return RpeConfig(**kwargs)


def _load_intra_agent_rpe_config(section: Dict[str, Any]) -> IntraAgentRpeConfig:
    base = _load_rpe_config(section)
    kwargs = dict(base.__dict__)
    if "temporal_offsets" in section:
        kwargs["temporal_offsets"] = section["temporal_offsets"]
    return IntraAgentRpeConfig(**kwargs)


def load_metrics_config(path: str) -> MetricsConfig:
    """Load the `metrics:` section of a metrics config YAML file."""
    with open(path, "r") as f:
        raw_config = yaml.safe_load(f) or {}
    metrics_raw = raw_config.get("metrics") or {}

    return MetricsConfig(
        psnr=_load_toggle(metrics_raw.get("psnr") or {}, default_enabled=True),
        ssim=_load_toggle(metrics_raw.get("ssim") or {}, default_enabled=True),
        lpips=_load_toggle(metrics_raw.get("lpips") or {}, default_enabled=False),
        fvd=_load_toggle(metrics_raw.get("fvd") or {}, default_enabled=False),
        intra_agent_rpe=_load_intra_agent_rpe_config(metrics_raw.get("intra_agent_rpe") or {}),
        inter_agent_rpe=_load_rpe_config(metrics_raw.get("inter_agent_rpe") or {}),
    )
