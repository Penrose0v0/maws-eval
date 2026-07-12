"""PSNR (peak signal-to-noise ratio) between ground-truth and generated
RGB video frames.
"""

import numpy as np

from maws_eval.metrics.aggregate import FrameMetricResult, validate_matching_shapes


def compute_psnr(
    gt_video: np.ndarray,
    gen_video: np.ndarray,
    max_pixel_value: float = 255.0,
) -> FrameMetricResult:
    """Frame-wise PSNR between two [T, H, W, C] RGB videos.

    Identical frames yield `inf` (zero MSE), matching the standard PSNR
    definition rather than clamping to a fake finite value.
    """
    validate_matching_shapes(gt_video, gen_video)

    gt = gt_video.astype(np.float64)
    gen = gen_video.astype(np.float64)

    num_frames = gt.shape[0]
    per_frame = []
    for t in range(num_frames):
        mse = float(np.mean((gt[t] - gen[t]) ** 2))
        if mse == 0.0:
            per_frame.append(float("inf"))
        else:
            per_frame.append(20 * np.log10(max_pixel_value) - 10 * np.log10(mse))

    per_frame_arr = np.array(per_frame, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        # mean/std can be inf/nan when frames match exactly (mse == 0);
        # that's the mathematically correct result, not a bug.
        mean = float(np.mean(per_frame_arr))
        std = float(np.std(per_frame_arr))

    return FrameMetricResult(
        mean=mean,
        std=std,
        per_frame=per_frame,
        num_frames=num_frames,
    )
