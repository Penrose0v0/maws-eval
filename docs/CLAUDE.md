# CLAUDE.md

## Project

This repository implements an evaluation pipeline for action-conditioned multi-agent video world models.

The initial target is dual-agent Minecraft video data collected by SolarisEngine. The two agents are in the same world and share a synchronized global timestep.

This repository is evaluation-only. Solaris and Gamma-World run in separate containers and export generated videos. This repository only loads ground-truth data, loads generated data, computes metrics, and writes reports.

## Environment

The evaluation container uses:

```text
CUDA >= 12.8
GPU: RTX PRO 6000 Blackwell, sm_120
Python 3.10
PyTorch CUDA 12.8 wheel
```

Do not add dependencies that require older CUDA versions.

Avoid heavy dependencies unless necessary. Keep the evaluation code portable and easy to debug.

## Compared Models

The benchmark is intended to compare:

```text
Solaris / NYU VisionX
Gamma-World / NVIDIA
```

on synchronized dual-agent Minecraft video generation.

Do not implement model inference, model training, Minecraft simulation, or data collection in this repository.

## Metrics

Implement support for:

```text
FVD
PSNR
SSIM
LPIPS
intra-agent RPE
inter-agent RPE
```

Metric implementations must be explicit and honest. Do not return fake metric values. If a metric is not implemented yet, raise `NotImplementedError` with a clear message.

## Current Scope

The exact dataset format is not finalized yet.

Do not hard-code a final data layout.

Instead, implement flexible interfaces that can later be connected to the final dataset format.

The code should separate:

```text
dataset schema
video loading
trajectory loading
camera utilities
metric computation
aggregation
CLI entry points
```

## Expected Repository Structure

Create or maintain this structure:

```text
multiagent-worldsim-eval/
  README.md
  CLAUDE.md
  pyproject.toml

  configs/
    metrics/default.yaml

  src/maws_eval/
    __init__.py

    data/
      __init__.py
      schema.py
      video_io.py
      loader.py
      validate.py

    geometry/
      __init__.py
      camera.py
      projection.py
      pairs.py

    metrics/
      __init__.py
      psnr.py
      ssim.py
      lpips_metric.py
      fvd.py
      rpe.py
      aggregate.py

    cli/
      __init__.py
      validate_dataset.py
      run_metrics.py

  tests/
    test_camera.py
    test_video_io.py
    test_metrics_basic.py
```

## Implementation Priority

Implement in this order:

1. Basic package scaffold.
2. Config loading.
3. Video/frame loading utilities.
4. Camera intrinsics and pose utility functions.
5. PSNR and SSIM.
6. LPIPS wrapper.
7. Metric aggregation utilities.
8. CLI skeleton for running metrics.
9. Placeholder interfaces for FVD and RPE.
10. Unit tests.

Do not spend time finalizing the dataset format yet.

## Data Abstraction

Create abstract or lightweight data classes for the evaluation pipeline.

The code should be able to represent:

```text
Episode
AgentTrajectory
FrameSequence
CameraIntrinsics
CameraPose
ActionSequence
GeneratedSequence
```

These classes should not assume the final on-disk layout.

The loader can initially support a simple temporary layout for testing, but the layout must be easy to replace later.

## Metric Definitions

### PSNR / SSIM

Compute frame-wise image similarity between ground-truth RGB frames and generated RGB frames.

Inputs:

```text
gt_video: Tensor or ndarray with shape [T, H, W, C]
gen_video: Tensor or ndarray with shape [T, H, W, C]
```

Return:

```text
mean
std
per_frame values
num_frames
```

### LPIPS

Implement a wrapper around the `lpips` package.

The implementation should support batched frame comparison.

Do not require LPIPS for basic CPU-only unit tests.

### FVD

Create a clean interface for FVD.

If a correct implementation is not available immediately, raise `NotImplementedError`.

Do not produce fake FVD values.

### Intra-Agent RPE

RPE should compare geometry consistency between frames from the same agent.

The final implementation may use generated RGB frames, known camera poses, known camera intrinsics, and estimated RGB correspondences.

For now, create the interface and basic pair-sampling logic.

### Inter-Agent RPE

RPE should compare geometry consistency between frames from different agents.

For the initial implementation, support same-timestep cross-agent pairs:

```text
agent_0 at timestep t
agent_1 at timestep t
```

For now, create the interface and basic pair-sampling logic.

## Pair Sampling

Implement pair sampling independently from the final data layout.

Support:

```text
intra-agent temporal offsets: [1, 2, 4, 8]
inter-agent same-timestep pairs
```

Return explicit pair objects containing:

```text
agent_a
timestep_a
agent_b
timestep_b
pair_type
```

## CLI Requirements

Implement CLI entry points, but keep them flexible because the final dataset format is undecided.

Initial commands:

```bash
python -m maws_eval.cli.run_metrics \
  --config configs/metrics/default.yaml \
  --output results/metrics.json
```

and:

```bash
python -m maws_eval.cli.validate_dataset \
  --config configs/metrics/default.yaml
```

The CLI may use a temporary demo loader until the final dataset format is defined.

## Testing Requirements

Create small synthetic tests that do not require real Minecraft data.

At minimum test:

```text
intrinsics conversion from FOV to camera matrix
pose matrix validation
video loading from frames
PSNR identity case
SSIM identity case
pair sampler for intra-agent pairs
pair sampler for inter-agent pairs
metric aggregation
```

Do not require GPU for unit tests unless the metric truly needs it.

## Coding Standards

Use Python 3.10+.

Prefer:

```text
type hints
dataclasses
small functions
clear errors
deterministic behavior
unit tests
```

Avoid:

```text
global mutable state
silent fallback behavior
hard-coded absolute paths
fake metric outputs
large framework dependencies
premature dataset-format assumptions
```

## Development Rule

Before making large changes, inspect the existing repository structure.

Prefer incremental implementation:

```text
scaffold first
utilities second
basic metrics third
CLI fourth
FVD/RPE later
```

Do not rewrite unrelated files.

When unsure, implement the interface, add tests, and leave an explicit TODO explaining the missing assumption.


## Raw SolarisEngine Trajectory Adapter

SolarisEngine may export a single raw per-frame trajectory file instead of separated `actions.jsonl` and `poses.jsonl`.

Do not require SolarisEngine to change its export format.

The evaluation code must support parsing a raw trajectory file where each frame entry looks like:

```json
{
  "x": 9092.5,
  "y": 76,
  "z": -10888.5,
  "yaw": 1.471,
  "pitch": 0.196,
  "action": {
    "forward": false,
    "back": false,
    "left": false,
    "right": false,
    "jump": false,
    "sprint": false,
    "sneak": false,
    "camera": [0, 0],
    "attack": false,
    "use": false,
    "mount": false,
    "dismount": false,
    "place_block": false,
    "place_entity": false,
    "mine": false,
    "hotbar.1": false,
    "hotbar.2": false,
    "hotbar.3": false,
    "hotbar.4": false,
    "hotbar.5": false,
    "hotbar.6": false,
    "hotbar.7": false,
    "hotbar.8": false,
    "hotbar.9": false
  },
  "inventory": {},
  "renderTime": 1783068396777,
  "physicsTime": 136401.142173,
  "worldAgeTicks": 2762,
  "isInWater": false,
  "frame_count": 0,
  "episode_id": 0,
  "relativeTimeMs": 0.0,
  "epochTime": 1783068396.777,
  "extra_info": {
    "seed": 42
  }
}
```

This file may be either:

```text
JSON array: [ {...}, {...}, ... ]
JSONL: one JSON object per line
```

The adapter must support both formats.

### Parsing Rules

For each frame entry:

```text
timestep = frame_count
position = [x, y, z]
yaw = yaw
pitch = pitch
action = action
relative_time_ms = relativeTimeMs
episode_id = episode_id
seed = extra_info.seed, if present
```

Keep the raw entry available optionally for debugging.

### Pose Assumptions

The raw `x, y, z` fields are treated as the best available position.

Do not assume they are exact camera-center coordinates unless metadata explicitly says so.

Use:

```text
position_type = "unknown_or_player_position"
```

unless the dataset config overrides it.

The raw `yaw` and `pitch` values appear to be radians in current SolarisEngine exports, but the adapter must not hard-code this globally.

The dataset config should allow:

```yaml
pose:
  angle_unit: radian
  position_type: unknown_or_player_position
```

### Action Parsing

Use the nested `action` dictionary directly.

Do not convert it to a 23-dimensional vector unless a model-specific adapter explicitly requests it.

The canonical action order, when vectorization is needed, is:

```text
forward
back
left
right
jump
sprint
sneak
attack
use
mount
dismount
place_block
place_entity
mine
hotbar.1
hotbar.2
hotbar.3
hotbar.4
hotbar.5
hotbar.6
hotbar.7
hotbar.8
hotbar.9
```

The `camera` action should remain separate as a 2D vector:

```text
camera = [yaw_delta, pitch_delta]
```

### Optional State

The following fields are optional state/debug fields:

```text
inventory
isInWater
worldAgeTicks
renderTime
physicsTime
epochTime
```

Do not require them for core metrics.

### Required Tests

Add tests for:

```text
loading raw trajectory from JSON array
loading raw trajectory from JSONL
extracting action dict
extracting pose fields
sorting by frame_count
detecting missing frame_count
handling missing optional fields
```
