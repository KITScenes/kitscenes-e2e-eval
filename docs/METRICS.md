# Metrics

## Displacement errors (ADE / FDE)

Computed as in the KITScenes paper:

1. **Common grid.** Every prediction is resampled to 5 Hz (0.2, 0.4, … s) by linear interpolation between its
   points. Grid times before its first point are extrapolated linearly from its first two points (a 2 Hz
   prediction starts at 0.5 s, so 0.2 s and 0.4 s are extrapolated).
2. **Error per grid time:** the 2-D distance in x and y to the reference trajectory at that time (z is not used).
3. **ADE@h** is the mean error over the grid times up to h, **FDE@h** the error at h. Each is averaged over all
   keyframes of the evaluation set.

The main horizon is **3 s** (15 grid times); 1, 2, 4 and 5 s are reported as well. A horizon beyond a model's
last predicted point is not scored (shown as `—`). `--extrapolate` extends the predictions linearly from their
last two points instead, which is how the paper's supplementary table reaches 5 s.

**Rounding** in printed tables: to three decimals first, then half-up to two (2.4848 → 2.485 → 2.49), as in the
paper. The JSON output (`--out`) keeps full precision.

**Per scenario:** ADE@3s is also reported per scenario of the 5 s annotation (`tags.5s.scenario` in the
evaluation set).

## Map compliance

Drivable-area and lanelet compliance and the centreline distance will follow in a later release.
