"""Tests for maws_eval.data.video_io."""

import cv2
import numpy as np
import pytest

from maws_eval.data.video_io import (
    align_to_generated_fps,
    align_to_generated_shape,
    get_video_fps,
    load_frame_sequence,
    load_side_by_side_video,
    load_stacked_video,
    load_video_frames,
    resample_frames_by_fps,
    resize_frames,
    split_side_by_side,
    split_stacked,
    write_quad_comparison_video,
    write_side_by_side_comparison_video,
)

# BGR colors, since cv2.VideoWriter expects BGR frames.
_BGR_COLORS = [
    (0, 0, 255),  # red
    (0, 255, 0),  # green
    (255, 0, 0),  # blue
]


def _write_video(path, colors_bgr, size=(8, 8), fps=10):
    height, width = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for color in colors_bgr:
        writer.write(np.full((height, width, 3), color, dtype=np.uint8))
    writer.release()


def test_load_video_frames_from_synthetic_video(tmp_path):
    path = tmp_path / "synthetic.mp4"
    _write_video(path, _BGR_COLORS)

    frames = load_video_frames(str(path))

    assert frames.shape == (len(_BGR_COLORS), 8, 8, 3)
    assert frames.dtype == np.uint8

    expected_rgb = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    for frame, expected in zip(frames, expected_rgb):
        assert np.abs(frame[0, 0].astype(int) - np.array(expected)).max() < 30


def test_load_video_frames_missing_file():
    with pytest.raises(ValueError, match="could not open"):
        load_video_frames("/nonexistent/path/video.mp4")


def test_load_frame_sequence(tmp_path):
    path = tmp_path / "synthetic.mp4"
    _write_video(path, _BGR_COLORS)

    seq = load_frame_sequence(str(path), timesteps=[0, 1, 2])

    assert seq.frames.shape == (3, 8, 8, 3)
    assert seq.timesteps == [0, 1, 2]


def test_split_side_by_side():
    left_source = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    right_source = np.full((2, 4, 4, 3), 255, dtype=np.uint8)
    composite = np.concatenate([left_source, right_source], axis=2)

    left, right = split_side_by_side(composite, num_splits=2)

    assert left.shape == (2, 4, 4, 3)
    assert right.shape == (2, 4, 4, 3)
    assert np.array_equal(left, left_source)
    assert np.array_equal(right, right_source)


def test_split_side_by_side_uneven_width_raises():
    frames = np.zeros((1, 4, 5, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="not evenly divisible"):
        split_side_by_side(frames, num_splits=2)


def test_load_side_by_side_video(tmp_path):
    path = tmp_path / "composite.mp4"
    # Left half red, right half green, achieved via two solid-color 16x8 frames
    # written at 16x8 resolution and split down the middle.
    _write_video(path, [(0, 0, 255)], size=(8, 16), fps=10)

    left, right = load_side_by_side_video(str(path), num_splits=2)

    assert left.shape[1:] == (8, 8, 3)
    assert right.shape[1:] == (8, 8, 3)


def test_split_stacked():
    top_source = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    bottom_source = np.full((2, 4, 4, 3), 255, dtype=np.uint8)
    composite = np.concatenate([top_source, bottom_source], axis=1)

    top, bottom = split_stacked(composite, num_splits=2)

    assert top.shape == (2, 4, 4, 3)
    assert bottom.shape == (2, 4, 4, 3)
    assert np.array_equal(top, top_source)
    assert np.array_equal(bottom, bottom_source)


def test_split_stacked_uneven_height_raises():
    frames = np.zeros((1, 5, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="not evenly divisible"):
        split_stacked(frames, num_splits=2)


def test_load_stacked_video(tmp_path):
    path = tmp_path / "composite.mp4"
    # 16x8 (HxW) frames split top/bottom into two 8x8 halves.
    _write_video(path, [(0, 0, 255)], size=(16, 8), fps=10)

    top, bottom = load_stacked_video(str(path), num_splits=2)

    assert top.shape[1:] == (8, 8, 3)
    assert bottom.shape[1:] == (8, 8, 3)


def test_get_video_fps(tmp_path):
    path = tmp_path / "synthetic.mp4"
    _write_video(path, _BGR_COLORS, fps=25)

    assert get_video_fps(str(path)) == pytest.approx(25.0, abs=1.0)


def test_get_video_fps_missing_file():
    with pytest.raises(ValueError, match="could not open"):
        get_video_fps("/nonexistent/path/video.mp4")


def test_resample_frames_by_fps_exact_downsampling():
    # 20 frames @ 20fps = 50ms spacing, marker value == frame index.
    frames = np.arange(20, dtype=np.uint8).reshape(20, 1, 1, 1)

    # 5 frames @ 10fps = 100ms spacing -> nearest source frame at each
    # of t=0,100,200,300,400ms is exactly index 0,2,4,6,8.
    resampled = resample_frames_by_fps(frames, source_fps=20.0, target_num_frames=5, target_fps=10.0)

    assert resampled.flatten().tolist() == [0, 2, 4, 6, 8]


def test_resample_frames_by_fps_upsampling_repeats_nearest():
    # 5 frames @ 10fps = 100ms spacing, marker value == frame index.
    frames = np.arange(5, dtype=np.uint8).reshape(5, 1, 1, 1)

    # 9 frames @ 20fps = 50ms spacing -> each source frame is the
    # nearest match for two consecutive target timestamps.
    resampled = resample_frames_by_fps(frames, source_fps=10.0, target_num_frames=9, target_fps=20.0)

    assert resampled.flatten().tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4]


def test_resample_frames_by_fps_rejects_non_positive_target():
    frames = np.zeros((3, 1, 1, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="target_num_frames"):
        resample_frames_by_fps(frames, source_fps=10.0, target_num_frames=0, target_fps=10.0)


def test_align_to_generated_fps_matches_shorter_lower_fps_sequence():
    gt_frames = np.arange(20, dtype=np.uint8).reshape(20, 1, 1, 1)  # 20fps, 1s
    gen_frames = np.zeros((5, 1, 1, 1), dtype=np.uint8)  # 10fps, 0.5s

    aligned = align_to_generated_fps(gt_frames, gt_fps=20.0, gen_frames=gen_frames, gen_fps=10.0)

    assert aligned.shape[0] == 5
    assert aligned.flatten().tolist() == [0, 2, 4, 6, 8]


def test_resize_frames_stretches_to_new_aspect_ratio():
    # 16:9-ish source, 3:2 target -- resize must stretch, not crop, so
    # the full source content (all four color quadrants) survives.
    frames = np.zeros((1, 8, 16, 3), dtype=np.uint8)
    frames[:, :4, :8] = (255, 0, 0)
    frames[:, :4, 8:] = (0, 255, 0)
    frames[:, 4:, :8] = (0, 0, 255)
    frames[:, 4:, 8:] = (255, 255, 0)

    resized = resize_frames(frames, height=6, width=6)

    assert resized.shape == (1, 6, 6, 3)
    # All four quadrants should still be present after stretching.
    assert tuple(resized[0, 0, 0]) == (255, 0, 0)
    assert tuple(resized[0, 0, 5]) == (0, 255, 0)
    assert tuple(resized[0, 5, 0]) == (0, 0, 255)
    assert tuple(resized[0, 5, 5]) == (255, 255, 0)


def test_align_to_generated_shape_matches_gen_resolution():
    gt_frames = np.zeros((3, 8, 16, 3), dtype=np.uint8)
    gen_frames = np.zeros((3, 4, 6, 3), dtype=np.uint8)

    aligned = align_to_generated_shape(gt_frames, gen_frames)

    assert aligned.shape == (3, 4, 6, 3)


def test_write_side_by_side_comparison_video(tmp_path):
    gt_frames = np.full((4, 8, 8, 3), (255, 0, 0), dtype=np.uint8)
    gen_frames = np.full((4, 8, 8, 3), (0, 255, 0), dtype=np.uint8)
    path = tmp_path / "comparison.mp4"

    write_side_by_side_comparison_video(str(path), gt_frames, gen_frames, fps=10.0)

    written = load_video_frames(str(path))
    assert written.shape == (4, 8, 16, 3)
    # Left half should be closer to red (GT), right half closer to green (generated).
    assert written[0, 4, 2].tolist()[0] > written[0, 4, 2].tolist()[1]  # left: R > G
    assert written[0, 4, 12].tolist()[1] > written[0, 4, 12].tolist()[0]  # right: G > R


def test_write_side_by_side_comparison_video_shape_mismatch_raises(tmp_path):
    gt_frames = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    gen_frames = np.zeros((4, 8, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="does not match"):
        write_side_by_side_comparison_video(str(tmp_path / "comparison.mp4"), gt_frames, gen_frames, fps=10.0)


def test_write_side_by_side_comparison_video_uses_h264(tmp_path):
    gt_frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    gen_frames = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    path = tmp_path / "comparison.mp4"

    write_side_by_side_comparison_video(str(path), gt_frames, gen_frames, fps=10.0)

    cap = cv2.VideoCapture(str(path))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).lower()
    cap.release()
    # avc1 is the container-level tag for H.264; either name confirms it's not mp4v.
    assert fourcc in ("h264", "avc1")


def test_write_quad_comparison_video(tmp_path):
    # 32x32 panels (64x64 combined): H.264 macroblocks are 16x16, so an
    # 8x8 panel packs all four sharp color quadrants into a single
    # macroblock and gets visibly distorted by compression; 32x32 avoids
    # that artifact while still being small/fast for a test.
    frame_shape = (3, 32, 32, 3)
    top_left = np.full(frame_shape, (255, 0, 0), dtype=np.uint8)  # GT Alpha: red
    top_right = np.full(frame_shape, (0, 255, 0), dtype=np.uint8)  # GT Bravo: green
    bottom_left = np.full(frame_shape, (0, 0, 255), dtype=np.uint8)  # Gen Alpha: blue
    bottom_right = np.full(frame_shape, (255, 255, 0), dtype=np.uint8)  # Gen Bravo: yellow
    path = tmp_path / "quad.mp4"

    write_quad_comparison_video(
        str(path), top_left, top_right, bottom_left, bottom_right, fps=10.0,
        labels=("GT Alpha", "GT Bravo", "Gen Alpha", "Gen Bravo"),
    )

    written = load_video_frames(str(path))
    assert written.shape == (3, 64, 64, 3)
    # Each panel's label is drawn near its own top-left corner, so sample
    # near each panel's far (bottom-right) corner instead, clear of text.
    assert written[0, 28, 28].tolist()[0] > 200  # top-left: red-ish
    assert written[0, 28, 60].tolist()[1] > 200  # top-right: green-ish
    assert written[0, 60, 28].tolist()[2] > 200  # bottom-left: blue-ish
    bottom_right_px = written[0, 60, 60].tolist()
    assert bottom_right_px[0] > 200 and bottom_right_px[1] > 200  # bottom-right: yellow-ish


def test_write_quad_comparison_video_shape_mismatch_raises(tmp_path):
    a = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    b = np.zeros((3, 8, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="all four panels must share shape"):
        write_quad_comparison_video(str(tmp_path / "quad.mp4"), a, a, a, b, fps=10.0)


def test_write_side_by_side_comparison_video_missing_ffmpeg_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)

    gt_frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    gen_frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        write_side_by_side_comparison_video(str(tmp_path / "x.mp4"), gt_frames, gen_frames, fps=10.0)
