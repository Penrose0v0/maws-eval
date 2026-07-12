## RPE Implementation Spec

Depth is not available in this benchmark.

Therefore, implement RPE as a **feature-based estimated reprojection error** using generated RGB frames, known camera intrinsics, and known camera poses.

Do not implement depth-based RPE.

Do not silently return fake or placeholder values.

### Goal

Given two generated frames from either the same agent or different agents:

```text
frame_a = generated RGB image at agent_a, timestep_a
frame_b = generated RGB image at agent_b, timestep_b
K_a, K_b = camera intrinsics
T_c2w_a, T_c2w_b = camera-to-world poses
```

compute whether matched visual points between the two images are geometrically consistent with the known camera poses.

### Pair Types

Intra-agent RPE:

```text
agent_a == agent_b
timestep_a != timestep_b
```

Inter-agent RPE:

```text
agent_a != agent_b
usually timestep_a == timestep_b for the initial implementation
```

Note (observed on real SolarisEngine data, solaris-new2): the two
agents' recordings commonly differ by ~1 frame at the tail. Same-timestep
sampling must use the intersection of both agents' available timesteps,
not assume equal frame counts.

The RPE computation is the same for both. Only the pair sampling differs.

### Algorithm

For each frame pair:

1. Convert both generated RGB frames to grayscale.
2. Detect local features in both frames.
3. Match descriptors between the two frames.
4. Filter bad matches.
5. Build projection matrices from known intrinsics and poses.
6. Triangulate matched points.
7. Reproject triangulated 3D points back into both images.
8. Compute pixel reprojection error.
9. Filter invalid points.
10. Return mean / median reprojection error and match statistics.

### Feature Matching

Use OpenCV.

Preferred first implementation:

```text
ORB detector
BFMatcher with Hamming distance
crossCheck=True
```

Implementation details:

```text
max_features = 2000
keep the best N matches sorted by descriptor distance
N = 500 by default
```

If fewer than `min_matches`, mark the pair invalid.

Default:

```text
min_matches = 30
```

### Camera Convention

Assume poses are stored as camera-to-world matrices:

```text
T_c2w: maps camera coordinates to world coordinates
```

For projection, convert to world-to-camera:

```text
T_w2c = inverse(T_c2w)
```

Then:

```text
P = K @ T_w2c[:3, :]
```

where `P` is a 3x4 projection matrix.

### Triangulation

Given matched pixel coordinates:

```text
points_a: shape [N, 2]
points_b: shape [N, 2]
P_a: shape [3, 4]
P_b: shape [3, 4]
```

use:

```python
cv2.triangulatePoints(P_a, P_b, points_a.T, points_b.T)
```

Convert homogeneous points:

```python
X = X_h[:3] / X_h[3]
```

### Reprojection

Project triangulated 3D points back into both cameras:

```python
x_a_hat = project(P_a, X)
x_b_hat = project(P_b, X)
```

Compute per-point error:

```python
err_a = ||x_a_hat - x_a||
err_b = ||x_b_hat - x_b||
err = 0.5 * (err_a + err_b)
```

### Validity Filtering

Discard points if:

```text
homogeneous depth is invalid
projected point is NaN or Inf
reprojected point is outside the image bounds
point is behind either camera
reprojection error is extremely large
```

Use a configurable outlier threshold:

```text
max_reprojection_error_px = 50.0
```

If fewer than `min_valid_matches` remain, mark the pair invalid.

Default:

```text
min_valid_matches = 20
```

### Output Per Pair

Return a dictionary like:

```json
{
  "pair_type": "intra",
  "agent_a": "agent_0",
  "timestep_a": 12,
  "agent_b": "agent_0",
  "timestep_b": 16,
  "valid": true,
  "mean_rpe_px": 2.31,
  "median_rpe_px": 1.74,
  "num_matches": 184,
  "num_valid_matches": 121,
  "valid_ratio": 0.657
}
```

If invalid:

```json
{
  "pair_type": "inter",
  "agent_a": "agent_0",
  "timestep_a": 12,
  "agent_b": "agent_1",
  "timestep_b": 12,
  "valid": false,
  "reason": "too_few_valid_matches",
  "num_matches": 18,
  "num_valid_matches": 4
}
```

### Aggregation

Aggregate only valid pairs.

Report:

```text
mean_rpe_px
median_rpe_px
std_rpe_px
num_pairs
num_valid_pairs
valid_pair_ratio
mean_num_valid_matches
```

Do not hide invalid pairs. They are important diagnostic information.

### Important Caveat

This metric is not ground-truth-depth RPE.

It is an estimated geometry-consistency metric based on visual correspondences. It can fail if:

```text
the generated images are blurry
the generated images have too few corners/textures
the two views have little overlap
feature matching fails
the generated image content is visually inconsistent
```

Therefore, always report match counts and valid-pair ratio together with RPE.

A model with low valid-pair ratio should not be considered geometrically good just because the remaining valid pairs have low RPE.
