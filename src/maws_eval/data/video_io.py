"""Video / frame loading utilities.

Reads generated and ground-truth video into frame arrays (shape
[T, H, W, 3], RGB, uint8) independent of the final dataset layout.

`load_video_frames`/`load_frame_sequence` decode a plain single-agent
video file. `split_side_by_side`/`load_side_by_side_video` split a
composite video containing multiple agents side-by-side into per-agent
frame arrays. `write_side_by_side_comparison_video` (one agent, GT vs
generated) and `write_quad_comparison_video` (both agents' GT and
generated frames in one 2x2-grid mp4) write already time/shape-aligned
frames back out for visual review (not a metric).

gamma-world's fixed export format (observed in
/root/share/datasets/results/gamma-world) writes one `generated.mp4`
per batch containing BOTH agents side-by-side in a single frame
(960x320 = two 480x320 halves, left=first agent/right=second agent),
at 16fps, with fewer frames than the corresponding ground-truth episode
(e.g. 189 generated frames @16fps vs 348 ground-truth frames @20fps for
the same episode).

`get_video_fps`/`resample_frames_by_fps`/`align_to_generated_fps` align
two sequences recorded at different frame rates onto a common,
real-time-based timeline (nearest-neighbor by elapsed time), rather
than assuming equal frame counts or truncating by raw index.

Ground truth (1280x720, 16:9) and gamma-world generated frames
(480x320, 3:2) also differ in resolution *and* aspect ratio.
Empirically (compare first-frame content: HUD popup extent, crosshair
position), gamma-world's generated frame is the same full field of view
as ground truth, non-uniformly squashed to its output resolution — not
a crop. So `resize_frames`/`align_to_generated_shape` resize by
stretching (independent width/height scale factors) rather than
cropping to preserve aspect ratio.

Solaris's export format (observed in
/root/share/datasets/results/solaris/eval_solaris_new2) is different
again: one `video_{N}.mp4` per episode with both agents stacked
top-to-bottom (704x640 = two 352x640 halves, top=first agent,
bottom=second agent) at 20fps (matching ground truth's fps exactly),
with fewer frames than ground truth (~117 frames vs a few hundred to a
few thousand, depending on episode). Empirically it is also a stretched
full-FOV view, not a crop, same as gamma-world (see
`split_stacked`/`load_stacked_video`). data/loader.py's demo loader
picks between per-model layouts (`split_side_by_side` vs
`split_stacked`) via a small adapter registry rather than a single
hard-coded assumption.
"""

import shutil
import subprocess
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from maws_eval.data.schema import FrameSequence


def load_video_frames(path: str) -> np.ndarray:
    """Decode all frames of a video file into an RGB frame array.

    Returns an array of shape [T, H, W, 3], dtype uint8, RGB channel
    order (OpenCV decodes as BGR internally).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open video file {path!r}")

    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"video file {path!r} contains no frames")

    return np.stack(frames, axis=0)


def load_frame_sequence(path: str, timesteps: Optional[Sequence[int]] = None) -> FrameSequence:
    """Load a video file into a FrameSequence."""
    return FrameSequence(frames=load_video_frames(path), timesteps=timesteps)


def split_side_by_side(frames: np.ndarray, num_splits: int = 2) -> Tuple[np.ndarray, ...]:
    """Split composite frames containing multiple agents side-by-side.

    Splits each frame along the width axis into `num_splits` equal-width
    parts, in left-to-right order. gamma-world exports both agents as
    one video this way (left half = first agent, right half = second
    agent; see module docstring).
    """
    width = frames.shape[2]
    if width % num_splits != 0:
        raise ValueError(f"frame width {width} is not evenly divisible into {num_splits} splits")

    split_width = width // num_splits
    return tuple(
        frames[:, :, i * split_width : (i + 1) * split_width, :] for i in range(num_splits)
    )


def load_side_by_side_video(path: str, num_splits: int = 2) -> Tuple[np.ndarray, ...]:
    """Load a side-by-side composite video and split it into per-agent frames."""
    return split_side_by_side(load_video_frames(path), num_splits=num_splits)


def split_stacked(frames: np.ndarray, num_splits: int = 2) -> Tuple[np.ndarray, ...]:
    """Split composite frames containing multiple agents stacked top-to-bottom.

    Splits each frame along the height axis into `num_splits`
    equal-height parts, in top-to-bottom order. Solaris exports both
    agents as one video this way (top = first agent, bottom = second
    agent; see module docstring).
    """
    height = frames.shape[1]
    if height % num_splits != 0:
        raise ValueError(f"frame height {height} is not evenly divisible into {num_splits} splits")

    split_height = height // num_splits
    return tuple(
        frames[:, i * split_height : (i + 1) * split_height, :, :] for i in range(num_splits)
    )


def load_stacked_video(path: str, num_splits: int = 2) -> Tuple[np.ndarray, ...]:
    """Load a top-to-bottom stacked composite video and split it into per-agent frames."""
    return split_stacked(load_video_frames(path), num_splits=num_splits)


def get_video_fps(path: str) -> float:
    """Read a video file's declared frame rate."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open video file {path!r}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()

    if not fps or fps <= 0:
        raise ValueError(f"video file {path!r} reports an invalid fps: {fps!r}")
    return float(fps)


def resample_frames_by_fps(
    frames: np.ndarray,
    source_fps: float,
    target_num_frames: int,
    target_fps: float,
) -> np.ndarray:
    """Nearest-neighbor resample `frames` onto a new, real-time-based timeline.

    `frames` is assumed uniformly spaced at `source_fps` starting at
    t=0. Returns `target_num_frames` frames, one per timestamp spaced at
    `target_fps` (also starting at t=0), each picked from whichever
    source frame is closest in elapsed time. This aligns sequences
    recorded at different frame rates without assuming equal frame
    counts or truncating by raw index.
    """
    if target_num_frames <= 0:
        raise ValueError("target_num_frames must be positive")

    source_timestamps_ms = np.arange(frames.shape[0]) * (1000.0 / source_fps)
    target_timestamps_ms = np.arange(target_num_frames) * (1000.0 / target_fps)

    indices = np.array(
        [int(np.argmin(np.abs(source_timestamps_ms - t))) for t in target_timestamps_ms]
    )
    return frames[indices]


def align_to_generated_fps(
    gt_frames: np.ndarray,
    gt_fps: float,
    gen_frames: np.ndarray,
    gen_fps: float,
) -> np.ndarray:
    """Resample gt_frames onto gen_frames' real-time timeline.

    Returns a ground-truth frame array with the same length as
    `gen_frames`, matched by elapsed time rather than raw frame index.
    Assumes `gen_frames` covers a duration within `gt_frames`' duration,
    which holds for gamma-world (shorter, lower-fps rollouts than the
    corresponding ground-truth episode).
    """
    return resample_frames_by_fps(
        gt_frames,
        source_fps=gt_fps,
        target_num_frames=gen_frames.shape[0],
        target_fps=gen_fps,
    )


def resize_frames(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize every frame to (height, width), stretching if the aspect
    ratio changes rather than cropping (see module docstring)."""
    return np.stack(
        [cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA) for frame in frames]
    )


def align_to_generated_shape(gt_frames: np.ndarray, gen_frames: np.ndarray) -> np.ndarray:
    """Resize gt_frames to gen_frames' (height, width) by stretching."""
    height, width = gen_frames.shape[1:3]
    return resize_frames(gt_frames, height=height, width=width)


def _pad_to_even(frame: np.ndarray) -> np.ndarray:
    """Pad a frame's height/width to even numbers (edge-replicate).

    libx264's yuv420p output requires even dimensions (2x2 chroma
    subsampling); most of our real frames already are, but this keeps
    the writer correct for arbitrary/odd-sized inputs too.
    """
    height, width = frame.shape[:2]
    pad_h, pad_w = height % 2, width % 2
    if not pad_h and not pad_w:
        return frame
    return np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def _write_bgr_frames_via_ffmpeg(path: str, frames_bgr: List[np.ndarray], fps: float) -> None:
    """Pipe already-composed BGR frames into ffmpeg's libx264 encoder.

    Used instead of cv2.VideoWriter: this environment's OpenCV build can
    only write the older MPEG-4 Part 2 ("mp4v") codec, which most
    standard players/browsers (including VSCode's built-in video
    preview) fail to open. Requires the `ffmpeg` CLI on PATH (already a
    project dependency, see Dockerfile).
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "writing a comparison video requires the 'ffmpeg' CLI on PATH "
            "(used to encode H.264 output; cv2.VideoWriter in this environment "
            "cannot)."
        )

    padded_frames = [_pad_to_even(frame) for frame in frames_bgr]
    out_height, out_width = padded_frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{out_width}x{out_height}", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        path,
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in padded_frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with code {return_code} while writing {path!r}")


def _label_frame(frame_bgr: np.ndarray, label: str, origin: Tuple[int, int]) -> None:
    cv2.putText(frame_bgr, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


def write_side_by_side_comparison_video(
    path: str,
    gt_frames: np.ndarray,
    gen_frames: np.ndarray,
    fps: float,
    labels: Tuple[str, str] = ("GT", "Generated"),
) -> None:
    """Write GT and generated frames side-by-side into one mp4, for visual review.

    `gt_frames`/`gen_frames` must already share shape [T, H, W, 3] (see
    align_to_generated_fps/align_to_generated_shape).
    """
    if gt_frames.shape != gen_frames.shape:
        raise ValueError(
            f"gt_frames shape {gt_frames.shape} does not match gen_frames shape "
            f"{gen_frames.shape}; align frames before writing a comparison video"
        )

    num_frames, _, width = gt_frames.shape[:3]
    combined_frames = []
    for t in range(num_frames):
        left = cv2.cvtColor(gt_frames[t], cv2.COLOR_RGB2BGR)
        right = cv2.cvtColor(gen_frames[t], cv2.COLOR_RGB2BGR)
        combined = np.concatenate([left, right], axis=1)
        _label_frame(combined, labels[0], (10, 25))
        _label_frame(combined, labels[1], (width + 10, 25))
        combined_frames.append(combined)

    _write_bgr_frames_via_ffmpeg(path, combined_frames, fps)


def write_quad_comparison_video(
    path: str,
    top_left: np.ndarray,
    top_right: np.ndarray,
    bottom_left: np.ndarray,
    bottom_right: np.ndarray,
    fps: float,
    labels: Tuple[str, str, str, str] = ("top-left", "top-right", "bottom-left", "bottom-right"),
) -> None:
    """Write four aligned frame sequences into one mp4, arranged in a 2x2 grid.

    All four inputs must already share shape [T, H, W, 3] (see
    align_to_generated_fps/align_to_generated_shape). Intended use here:
    top row = GT (one panel per agent), bottom row = generated (same
    agent order), so GT-vs-generated is a vertical comparison per agent
    and agent-vs-agent is a horizontal comparison per row.
    """
    panels = (top_left, top_right, bottom_left, bottom_right)
    shapes = {panel.shape for panel in panels}
    if len(shapes) != 1:
        raise ValueError(f"all four panels must share shape [T, H, W, 3], got {[p.shape for p in panels]}")

    num_frames, height, width = top_left.shape[:3]
    label_origins = [(10, 25), (width + 10, 25), (10, height + 25), (width + 10, height + 25)]

    combined_frames = []
    for t in range(num_frames):
        top = np.concatenate(
            [cv2.cvtColor(top_left[t], cv2.COLOR_RGB2BGR), cv2.cvtColor(top_right[t], cv2.COLOR_RGB2BGR)], axis=1
        )
        bottom = np.concatenate(
            [cv2.cvtColor(bottom_left[t], cv2.COLOR_RGB2BGR), cv2.cvtColor(bottom_right[t], cv2.COLOR_RGB2BGR)],
            axis=1,
        )
        combined = np.concatenate([top, bottom], axis=0)
        for label, origin in zip(labels, label_origins):
            _label_frame(combined, label, origin)
        combined_frames.append(combined)

    _write_bgr_frames_via_ffmpeg(path, combined_frames, fps)
