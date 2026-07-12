"""FVD (Frechet Video Distance).

Unlike PSNR/SSIM/LPIPS, FVD is not a per-pair metric: it is the Frechet
distance between two SETS of I3D (Kinetics-400) feature vectors — one
set extracted from ground-truth clips, one from generated clips —
analogous to FID for images. `compute_fvd` therefore takes two
collections of videos, not a single (gt_video, gen_video) pair, and
needs enough clips in each set for the feature covariance matrix to be
meaningful (a handful of clips will run but the number is statistically
weak; treat single-digit-clip-count results as indicative only).

There is no official PyPI-hosted I3D checkpoint. Per-repo convention
(StyleGAN-V, VideoGPT, MCVD, and most other FVD implementations) uses
the same torchscript checkpoint, historically hosted at:
https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt
This is a third-party (not first-party/official) host and could
disappear; if the checkpoint can't be fetched and isn't already cached,
`compute_fvd` raises rather than fabricating a value. Requires the
optional `fvd` extra (`pip install -e ".[fvd]"`, which pulls in torch).
"""

import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

_I3D_CHECKPOINT_URL = "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"


@dataclass
class FvdResult:
    """FVD between two sets of videos, plus how many clips backed it."""

    fvd: float
    num_gt_clips: int
    num_gen_clips: int


def _default_weights_path() -> str:
    override = os.environ.get("MAWS_EVAL_FVD_WEIGHTS")
    if override:
        return override
    model_cache_dir = os.environ.get("MAWS_EVAL_MODEL_CACHE_DIR", "/root/share/models")
    return os.path.join(model_cache_dir, "fvd", "i3d_torchscript.pt")


def _ensure_i3d_weights(path: str) -> str:
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        urllib.request.urlretrieve(_I3D_CHECKPOINT_URL, path)
    except Exception as e:
        raise RuntimeError(
            f"could not download I3D checkpoint from {_I3D_CHECKPOINT_URL!r} to "
            f"{path!r} (no cached copy found either): {e}. Set MAWS_EVAL_FVD_WEIGHTS "
            "to point at a local copy if this host is unreachable."
        ) from e
    return path


def _load_i3d_model(weights_path: Optional[str], device: str):
    import torch

    path = _ensure_i3d_weights(weights_path or _default_weights_path())
    model = torch.jit.load(path, map_location=device)
    model.eval()
    model.to(device)
    return model


def _videos_to_clips(videos: Sequence[np.ndarray], clip_len: int) -> List[np.ndarray]:
    """Split each video into non-overlapping clip_len-frame clips.

    A trailing remainder shorter than clip_len is dropped, not padded.
    """
    clips = []
    for video in videos:
        num_frames = video.shape[0]
        for start in range(0, num_frames - clip_len + 1, clip_len):
            clips.append(video[start : start + clip_len])
    return clips


def _extract_i3d_features(model, clips: List[np.ndarray], device: str, batch_size: int) -> np.ndarray:
    import torch

    features = []
    with torch.no_grad():
        for start in range(0, len(clips), batch_size):
            batch = clips[start : start + batch_size]
            arr = np.stack(batch).astype(np.float32)  # [B, T, H, W, C]
            tensor = torch.from_numpy(arr).permute(0, 4, 1, 2, 3).contiguous().to(device)  # [B, C, T, H, W]
            feats = model(tensor, rescale=True, resize=True, return_features=True)
            features.append(feats.detach().cpu().numpy())
    return np.concatenate(features, axis=0)


def _frechet_distance(
    mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray
) -> float:
    from scipy import linalg

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean))


def compute_fvd(
    gt_videos: Sequence[np.ndarray],
    gen_videos: Sequence[np.ndarray],
    clip_len: int = 16,
    device: Optional[str] = None,
    weights_path: Optional[str] = None,
    batch_size: int = 8,
) -> FvdResult:
    """FVD between two sets of RGB videos ([T, H, W, 3], 0-255 each).

    Each video is split into non-overlapping `clip_len`-frame clips;
    clips shorter than `clip_len` are dropped. Videos may differ in
    resolution (I3D resizes to 224x224 internally) but should already
    share a frame rate — a `clip_len`-frame clip represents a different
    real-world duration at different fps, which would bias the
    comparison (see data/video_io.py's fps-alignment helpers).
    """
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = _load_i3d_model(weights_path, device)

    gt_clips = _videos_to_clips(gt_videos, clip_len)
    gen_clips = _videos_to_clips(gen_videos, clip_len)

    if not gt_clips or not gen_clips:
        raise ValueError(
            f"not enough frames to form a {clip_len}-frame clip: got "
            f"{len(gt_clips)} gt clips, {len(gen_clips)} gen clips"
        )

    gt_features = _extract_i3d_features(model, gt_clips, device, batch_size)
    gen_features = _extract_i3d_features(model, gen_clips, device, batch_size)

    mu1, sigma1 = gt_features.mean(axis=0), np.cov(gt_features, rowvar=False)
    mu2, sigma2 = gen_features.mean(axis=0), np.cov(gen_features, rowvar=False)

    fvd = _frechet_distance(mu1, sigma1, mu2, sigma2)
    return FvdResult(fvd=fvd, num_gt_clips=len(gt_clips), num_gen_clips=len(gen_clips))
