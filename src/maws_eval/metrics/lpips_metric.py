"""LPIPS wrapper around the `lpips` package (optional dependency, see
the `lpips` extra in pyproject.toml).
"""

from typing import List, Optional

import numpy as np

from maws_eval.metrics.aggregate import FrameMetricResult, validate_matching_shapes


def _frames_to_lpips_tensor(frames: np.ndarray):
    import torch

    normalized = frames.astype(np.float32) / 127.5 - 1.0  # [0, 255] -> [-1, 1]
    return torch.from_numpy(normalized).permute(0, 3, 1, 2).contiguous()


def load_lpips_model(net: str = "alex", device: Optional[str] = None):
    """Build an LPIPS model once, to reuse across many compute_lpips calls
    (each call is otherwise wasted work: re-downloads/reloads weights).
    """
    try:
        import lpips
        import torch
    except ImportError as e:
        raise ImportError(
            "load_lpips_model requires the optional 'lpips' extra: pip install -e '.[lpips]'"
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = lpips.LPIPS(net=net).to(device)
    model.eval()
    return model


def compute_lpips(
    gt_video: np.ndarray,
    gen_video: np.ndarray,
    net: str = "alex",
    device: Optional[str] = None,
    batch_size: int = 16,
    model=None,
) -> FrameMetricResult:
    """Frame-wise LPIPS between two [T, H, W, 3] RGB videos, batched.

    Requires the optional `lpips` extra (`pip install -e ".[lpips]"`);
    not required for the base CPU-only unit test suite. Pass a
    pre-built `model` (see load_lpips_model) to avoid reloading weights
    on every call, e.g. when comparing many episodes in a loop.
    """
    validate_matching_shapes(gt_video, gen_video)

    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "compute_lpips requires the optional 'lpips' extra: pip install -e '.[lpips]'"
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if model is None:
        model = load_lpips_model(net=net, device=device)

    gt_tensor = _frames_to_lpips_tensor(gt_video)
    gen_tensor = _frames_to_lpips_tensor(gen_video)

    num_frames = gt_video.shape[0]
    per_frame: List[float] = []
    with torch.no_grad():
        for start in range(0, num_frames, batch_size):
            end = min(start + batch_size, num_frames)
            scores = model(gt_tensor[start:end].to(device), gen_tensor[start:end].to(device))
            per_frame.extend(scores.view(-1).detach().cpu().numpy().tolist())

    per_frame_arr = np.array(per_frame, dtype=np.float64)
    return FrameMetricResult(
        mean=float(np.mean(per_frame_arr)),
        std=float(np.std(per_frame_arr)),
        per_frame=per_frame,
        num_frames=num_frames,
    )
