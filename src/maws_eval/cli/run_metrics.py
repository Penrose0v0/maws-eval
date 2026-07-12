"""CLI: compute configured metrics and write a results JSON.

Usage:
    python -m maws_eval.cli.run_metrics \\
        --config configs/metrics/demo_solaris_gamma.yaml --output results/metrics.json \\
        [--save-comparisons results/comparisons/]

This CLI currently only knows how to load the temporary DEMO dataset
layout (solaris-new2 ground truth + a compared model's generated
output; see data/loader.py's discover_demo_episodes/load_demo_episode
and its GENERATED_DATASET_ADAPTERS registry for gamma-world vs Solaris)
— not a final dataset format, which is still undecided (see
docs/CLAUDE.md). `--config` selects the model via that config's
`dataset.model` key (configs/metrics/demo_solaris_gamma.yaml or
configs/metrics/demo_gt_vs_solaris.yaml).

`--save-comparisons <dir>` writes one mp4 per episode into `<dir>`, for
visual review (not a metric): a 2x2 grid with each agent's GT frames on
top and its generated frames below (only supported for exactly 2
agents).
"""

import argparse
import json
import os
import sys
from typing import List, Optional

from maws_eval.data.loader import (
    discover_demo_episodes,
    load_camera_config,
    load_demo_dataset_config,
    load_demo_episode,
    load_demo_trajectory,
    load_pose_config,
)
from maws_eval.data.video_io import (
    align_to_generated_fps,
    align_to_generated_shape,
    resample_frames_by_fps,
    write_quad_comparison_video,
)
from maws_eval.geometry.camera import intrinsics_from_fov, intrinsics_to_matrix, trajectory_to_camera_poses
from maws_eval.metrics.aggregate import (
    FrameMetricResult,
    aggregate_frame_metric_results,
    load_metrics_config,
)
from maws_eval.metrics.psnr import compute_psnr
from maws_eval.metrics.rpe import (
    RpePairResult,
    aggregate_rpe_results,
    compute_inter_agent_rpe,
    compute_intra_agent_rpe,
)
from maws_eval.metrics.ssim import compute_ssim


def _frame_result_to_dict(result: FrameMetricResult) -> dict:
    return {"mean": result.mean, "std": result.std, "num_frames": result.num_frames}


def _rpe_aggregate_to_dict(agg) -> dict:
    return {
        "mean_rpe_px": agg.mean_rpe_px,
        "median_rpe_px": agg.median_rpe_px,
        "std_rpe_px": agg.std_rpe_px,
        "num_pairs": agg.num_pairs,
        "num_valid_pairs": agg.num_valid_pairs,
        "valid_pair_ratio": agg.valid_pair_ratio,
        "mean_num_valid_matches": agg.mean_num_valid_matches,
    }


def _format_table(headers: List[str], rows: List[List[str]]) -> str:
    widths = [
        max(len(str(h)), *(len(str(row[i])) for row in rows)) if rows else len(str(h))
        for i, h in enumerate(headers)
    ]

    def fmt(cells: List[str]) -> str:
        return " | ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    lines = [fmt(headers), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="metrics config YAML (with a `dataset:` section)")
    parser.add_argument("--output", required=True, help="path to write the results JSON")
    parser.add_argument("--gt-dir", default=None, help="override dataset.gt_dir from the config")
    parser.add_argument("--generated-dir", default=None, help="override dataset.generated_dir from the config")
    parser.add_argument("--episodes", default=None, help="comma-separated episode ids; default: all discovered")
    parser.add_argument(
        "--save-comparisons",
        default=None,
        help="directory to write one 2x2 GT/generated comparison video per episode into (2 agents only)",
    )
    args = parser.parse_args(argv)

    metrics_config = load_metrics_config(args.config)
    dataset_config = load_demo_dataset_config(args.config)
    gt_dir = args.gt_dir or dataset_config.gt_dir
    generated_dir = args.generated_dir or dataset_config.generated_dir
    agents = dataset_config.agents
    model = dataset_config.model

    need_rpe = metrics_config.intra_agent_rpe.enabled or metrics_config.inter_agent_rpe.enabled
    pose_config = load_pose_config(args.config) if need_rpe else None
    camera_config = load_camera_config(args.config) if need_rpe else None

    episode_ids = (
        args.episodes.split(",")
        if args.episodes
        else discover_demo_episodes(gt_dir, generated_dir, agents, model=model)
    )
    if not episode_ids:
        print(f"no episodes found under gt_dir={gt_dir!r} generated_dir={generated_dir!r}", file=sys.stderr)
        return 1

    if args.save_comparisons:
        os.makedirs(args.save_comparisons, exist_ok=True)

    compute_lpips = None
    lpips_model = None
    if metrics_config.lpips.enabled:
        from maws_eval.metrics.lpips_metric import compute_lpips, load_lpips_model

        lpips_model = load_lpips_model()

    headers = ["episode", "agent"]
    if metrics_config.psnr.enabled:
        headers.append("psnr")
    if metrics_config.ssim.enabled:
        headers.append("ssim")
    if metrics_config.lpips.enabled:
        headers.append("lpips")
    if metrics_config.intra_agent_rpe.enabled:
        headers.append("intra_rpe_px")

    table_rows: List[List[str]] = []
    psnr_results: List[FrameMetricResult] = []
    ssim_results: List[FrameMetricResult] = []
    lpips_results: List[FrameMetricResult] = []
    fvd_gt_videos, fvd_gen_videos = [], []
    intra_rpe_results: List[RpePairResult] = []
    inter_rpe_results: List[RpePairResult] = []
    inter_rpe_rows: List[List[str]] = []

    if args.save_comparisons and len(agents) != 2:
        print(
            f"--save-comparisons only supports exactly 2 agents (config has {len(agents)}); "
            "comparison videos will be skipped",
            file=sys.stderr,
        )
    if metrics_config.inter_agent_rpe.enabled and len(agents) != 2:
        print(
            f"inter_agent_rpe only supports exactly 2 agents (config has {len(agents)}); "
            "it will be skipped",
            file=sys.stderr,
        )

    for episode_id in episode_ids:
        episode = load_demo_episode(episode_id, gt_dir, generated_dir, agents, model=model)
        gt_aligned_by_agent = {}
        gen_poses_by_agent = {}
        gen_K_by_agent = {}

        for agent in agents:
            gt = episode.gt_frames[agent]
            gen = episode.gen_frames[agent]
            gt_aligned = align_to_generated_shape(
                align_to_generated_fps(gt, episode.gt_fps, gen, episode.gen_fps), gen
            )
            gt_aligned_by_agent[agent] = gt_aligned

            row = [episode_id, agent]
            if metrics_config.psnr.enabled:
                r = compute_psnr(gt_aligned, gen)
                psnr_results.append(r)
                row.append(f"{r.mean:.2f}")
            if metrics_config.ssim.enabled:
                r = compute_ssim(gt_aligned, gen)
                ssim_results.append(r)
                row.append(f"{r.mean:.4f}")
            if metrics_config.lpips.enabled:
                r = compute_lpips(gt_aligned, gen, model=lpips_model)
                lpips_results.append(r)
                row.append(f"{r.mean:.4f}")

            if need_rpe:
                trajectory = load_demo_trajectory(gt_dir, episode_id, agent, pose_config)
                raw_poses, _ = trajectory_to_camera_poses(trajectory)
                gen_poses_by_agent[agent] = resample_frames_by_fps(
                    raw_poses,
                    source_fps=episode.gt_fps,
                    target_num_frames=gen.shape[0],
                    target_fps=episode.gen_fps,
                )
                gen_K_by_agent[agent] = intrinsics_to_matrix(
                    intrinsics_from_fov(
                        camera_config.fov_degrees,
                        width=gen.shape[2],
                        height=gen.shape[1],
                        fov_axis=camera_config.fov_axis,
                    )
                )

            if metrics_config.intra_agent_rpe.enabled:
                gen_timesteps = list(range(gen.shape[0]))
                intra_results, intra_agg = compute_intra_agent_rpe(
                    agent,
                    gen,
                    gen_timesteps,
                    gen_K_by_agent[agent],
                    gen_poses_by_agent[agent],
                    temporal_offsets=metrics_config.intra_agent_rpe.temporal_offsets,
                    max_features=metrics_config.intra_agent_rpe.max_features,
                    max_matches=metrics_config.intra_agent_rpe.max_matches,
                    min_matches=metrics_config.intra_agent_rpe.min_matches,
                    min_valid_matches=metrics_config.intra_agent_rpe.min_valid_matches,
                    max_reprojection_error_px=metrics_config.intra_agent_rpe.max_reprojection_error_px,
                )
                intra_rpe_results.extend(intra_results)
                row.append(f"{intra_agg.mean_rpe_px:.2f}" if intra_agg.num_valid_pairs else "n/a")

            table_rows.append(row)

            if metrics_config.fvd.enabled:
                target_num_frames = int(round(gt.shape[0] * episode.gen_fps / episode.gt_fps))
                fvd_gt_videos.append(
                    resample_frames_by_fps(
                        gt,
                        source_fps=episode.gt_fps,
                        target_num_frames=target_num_frames,
                        target_fps=episode.gen_fps,
                    )
                )
                fvd_gen_videos.append(gen)

        if metrics_config.inter_agent_rpe.enabled and len(agents) == 2:
            agent_a, agent_b = agents
            timesteps_a = list(range(episode.gen_frames[agent_a].shape[0]))
            timesteps_b = list(range(episode.gen_frames[agent_b].shape[0]))
            inter_results, inter_agg = compute_inter_agent_rpe(
                agent_a,
                episode.gen_frames[agent_a],
                timesteps_a,
                gen_K_by_agent[agent_a],
                gen_poses_by_agent[agent_a],
                agent_b,
                episode.gen_frames[agent_b],
                timesteps_b,
                gen_K_by_agent[agent_b],
                gen_poses_by_agent[agent_b],
                max_features=metrics_config.inter_agent_rpe.max_features,
                max_matches=metrics_config.inter_agent_rpe.max_matches,
                min_matches=metrics_config.inter_agent_rpe.min_matches,
                min_valid_matches=metrics_config.inter_agent_rpe.min_valid_matches,
                max_reprojection_error_px=metrics_config.inter_agent_rpe.max_reprojection_error_px,
            )
            inter_rpe_results.extend(inter_results)
            inter_rpe_rows.append(
                [
                    episode_id,
                    f"{inter_agg.mean_rpe_px:.2f}" if inter_agg.num_valid_pairs else "n/a",
                    f"{inter_agg.valid_pair_ratio:.2f}",
                    str(inter_agg.num_valid_pairs),
                    str(inter_agg.num_pairs),
                ]
            )

        if args.save_comparisons and len(agents) == 2:
            agent_a, agent_b = agents
            comparison_path = os.path.join(args.save_comparisons, f"{episode_id}_comparison.mp4")
            write_quad_comparison_video(
                comparison_path,
                gt_aligned_by_agent[agent_a],
                gt_aligned_by_agent[agent_b],
                episode.gen_frames[agent_a],
                episode.gen_frames[agent_b],
                fps=episode.gen_fps,
                labels=(f"GT {agent_a}", f"GT {agent_b}", f"Gen {agent_a}", f"Gen {agent_b}"),
            )

        print(f"done: episode {episode_id}", file=sys.stderr)

    overall_row = ["OVERALL", "-"]
    if metrics_config.psnr.enabled:
        overall_row.append(f"{aggregate_frame_metric_results(psnr_results).mean:.2f}")
    if metrics_config.ssim.enabled:
        overall_row.append(f"{aggregate_frame_metric_results(ssim_results).mean:.4f}")
    if metrics_config.lpips.enabled:
        overall_row.append(f"{aggregate_frame_metric_results(lpips_results).mean:.4f}")
    if metrics_config.intra_agent_rpe.enabled:
        overall_intra_agg = aggregate_rpe_results(intra_rpe_results)
        overall_row.append(f"{overall_intra_agg.mean_rpe_px:.2f}" if overall_intra_agg.num_valid_pairs else "n/a")
    table_rows.append(overall_row)

    print(f"model: {model}\n")
    print(_format_table(headers, table_rows))

    inter_rpe_agg_dict = None
    if metrics_config.inter_agent_rpe.enabled and inter_rpe_rows:
        overall_inter_agg = aggregate_rpe_results(inter_rpe_results)
        inter_rpe_agg_dict = _rpe_aggregate_to_dict(overall_inter_agg)
        inter_headers = ["episode", "mean_rpe_px", "valid_pair_ratio", "num_valid_pairs", "num_pairs"]
        inter_rows_with_overall = inter_rpe_rows + [
            [
                "OVERALL",
                f"{overall_inter_agg.mean_rpe_px:.2f}" if overall_inter_agg.num_valid_pairs else "n/a",
                f"{overall_inter_agg.valid_pair_ratio:.2f}",
                str(overall_inter_agg.num_valid_pairs),
                str(overall_inter_agg.num_pairs),
            ]
        ]
        print("\ninter-agent RPE:\n")
        print(_format_table(inter_headers, inter_rows_with_overall))

    fvd_result_dict = None
    if metrics_config.fvd.enabled:
        from maws_eval.metrics.fvd import compute_fvd

        fvd_result = compute_fvd(fvd_gt_videos, fvd_gen_videos)
        fvd_result_dict = {
            "fvd": fvd_result.fvd,
            "num_gt_clips": fvd_result.num_gt_clips,
            "num_gen_clips": fvd_result.num_gen_clips,
        }
        print(
            f"\nFVD = {fvd_result.fvd:.3f} "
            f"(gt_clips={fvd_result.num_gt_clips}, gen_clips={fvd_result.num_gen_clips})"
        )

    output = {
        "config": args.config,
        "gt_dir": gt_dir,
        "generated_dir": generated_dir,
        "model": model,
        "episodes": episode_ids,
        "per_episode": [
            dict(zip(headers, row)) for row in table_rows if row[0] != "OVERALL"
        ],
        "overall": {
            "psnr": _frame_result_to_dict(aggregate_frame_metric_results(psnr_results))
            if metrics_config.psnr.enabled
            else None,
            "ssim": _frame_result_to_dict(aggregate_frame_metric_results(ssim_results))
            if metrics_config.ssim.enabled
            else None,
            "lpips": _frame_result_to_dict(aggregate_frame_metric_results(lpips_results))
            if metrics_config.lpips.enabled
            else None,
            "intra_agent_rpe": _rpe_aggregate_to_dict(aggregate_rpe_results(intra_rpe_results))
            if metrics_config.intra_agent_rpe.enabled
            else None,
        },
        "inter_agent_rpe": {
            "per_episode": [dict(zip(inter_headers, row)) for row in inter_rpe_rows],
            "overall": inter_rpe_agg_dict,
        }
        if metrics_config.inter_agent_rpe.enabled and inter_rpe_rows
        else None,
        "fvd": fvd_result_dict,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nwrote {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
