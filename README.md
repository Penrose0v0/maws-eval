# multiagent-worldsim-eval

Evaluation pipeline for action-conditioned multi-agent video world models.

Compares dual-agent Minecraft video generation from Solaris (NYU VisionX) and
Gamma-World (NVIDIA) against synchronized ground-truth data collected by
SolarisEngine.

This repository is evaluation-only: it loads ground-truth data, loads
generated data, computes metrics, and writes reports. It does not implement
model inference, model training, Minecraft simulation, or data collection.

See [docs/CLAUDE.md](docs/CLAUDE.md) for project conventions and
[docs/RPE_SPEC.md](docs/RPE_SPEC.md) for the RPE metric specification.

## Install

```bash
pip install -e ".[dev]"
```

## Layout

```text
src/maws_eval/
  data/      dataset schema, video/trajectory loading, validation
  geometry/  camera intrinsics/pose utilities, pair sampling
  metrics/   PSNR, SSIM, LPIPS, FVD, RPE, aggregation
  cli/       CLI entry points
```

The exact dataset format is not finalized yet; interfaces in `data/` are
intentionally flexible rather than tied to a final on-disk layout.

## CLI

```bash
python -m maws_eval.cli.validate_dataset --config configs/metrics/default.yaml
python -m maws_eval.cli.run_metrics --config configs/metrics/default.yaml --output results/metrics.json
```

Both commands are currently scaffolding and not yet implemented.
