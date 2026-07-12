"""SSIM (structural similarity) between ground-truth and generated RGB
video frames.
"""

import numpy as np
from skimage.metrics import structural_similarity

from maws_eval.metrics.aggregate import FrameMetricResult, validate_matching_shapes


def compute_ssim(
    gt_video: np.ndarray,
    gen_video: np.ndarray,
    data_range: float = 255.0,
) -> FrameMetricResult:
    """Frame-wise SSIM between two [T, H, W, C] RGB videos."""
    validate_matching_shapes(gt_video, gen_video)

    num_frames = gt_video.shape[0]
    per_frame = [
        float(
            structural_similarity(
                gt_video[t], gen_video[t], channel_axis=-1, data_range=data_range
            )
        )
        for t in range(num_frames)
    ]

    per_frame_arr = np.array(per_frame, dtype=np.float64)
    return FrameMetricResult(
        mean=float(np.mean(per_frame_arr)),
        std=float(np.std(per_frame_arr)),
        per_frame=per_frame,
        num_frames=num_frames,
    )
