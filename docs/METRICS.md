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

Three compliance metrics test the predicted vehicle footprint against the scene's Lanelet2 map; a fourth measures how
far the predicted path runs from the lane centre. They need lanelet2 and the dataset's maps
(`pip install ".[map]"`, then `--map` with `--root` or `$KITSCENES_ROOT`; [INSTALL.md](INSTALL.md)). All checks are
2-D point queries against the lanelet layer of the map ([`lanelet_map.py`](../src/kitscenes_e2e_eval/lanelet_map.py)).

| Metric | Question | Reported |
|---|---|---|
| `drivable_compliance_strict_3s` | does the car stay on surface that a car may use? | % of keyframes |
| `drivable_compliance_paved_3s` | does the car stay on the paved road? | % of keyframes |
| `lanelet_compliance_3s` | does the car follow the lane structure? | % of keyframes |
| `centerline_dist_3s` | how far from the middle of a lane does the path run? | median over keyframes, m |

### Setup

- **Time grid.** Every prediction is put on the 5 Hz grid 0.2, 0.4, …, 3.0 s by linear interpolation that starts at
  the keyframe, (0, 0) at t = 0. Nothing is extrapolated: a 2 Hz prediction's 0.2 s point lies on the line from the
  keyframe to its 0.5 s point (unlike for ADE, where the first segment is extended backwards). 5 Hz predictions are
  used unchanged, 10 Hz ones at every second point. A prediction that does not reach 3 s gets no map metrics (`—`).
  One grid for every model matters: scored at its own rate, a 2 Hz model would be checked at 6 instead of 15 times
  and fail less often.
- **Map frame.** The points (z = 0 in the base frame) are placed in the map with the record's `keyframe_pose_world`
  and `map_origin` (`lanelet2.projection.UtmProjector`); maps are loaded with `lanelet2.io.loadRobust`, which drops
  malformed primitives and keeps the rest.
- **Footprint.** At each grid time the vehicle is a 5.40 × 1.95 m box centred on the predicted point (2.7 m front
  and rear, 0.975 m left and right). The recording car, a BMW 7 Series G12 (long wheelbase), is 5.24–5.26 × 1.90 m
  without mirrors, so the box is slightly conservative. The box heading is the direction from the mean of the
  previous 5 points (keyframe included) to the point; while the displacement is below 0.1 m (a standing car) the
  previous heading is kept, starting from the keyframe heading. The four corners are tested; the centre is not,
  since a box whose centre leaves the road already has corners outside.
- **Keyframe score.** For each check, a keyframe's first failure time is the earliest grid time at which any corner
  fails. A keyframe is **compliant** if it has none up to 3 s; a compliance metric is the share of compliant
  keyframes. One corner at one grid time is enough, so the metrics are deliberately strict: the recorded drives
  themselves are compliant in about 91 % (strict) to 96 % (paved) of the keyframes, mostly because human drivers
  touch bicycle lanes or the lanelets do not cover the full road width.

### Drivable compliance, strict

A corner passes if it lies inside at least one lanelet that Lanelet2's German traffic rules allow for vehicles:

```python
rules = traffic_rules.create(Locations.Germany, Participants.Vehicle)
hits  = geometry.findWithin2d(map.laneletLayer, BasicPoint2d(x, y), 0.0)   # every lanelet containing the point
ok    = any(rules.canPass(ll) for _, ll in hits)
```

`canPass` is true for subtype `road` and false for `bicycle_lane`, `crosswalk`, `emergency_lane` and `bus_lane`.
A corner fails off the map (sidewalk, parking area, beyond the mapped region) or when it is only on such a lanelet;
a crosswalk drawn over a road passes, because the road lanelet is hit too.

### Drivable compliance, paved

As strict, but `bicycle_lane`, `emergency_lane` and `bus_lane` lanelets also pass. Marked bicycle lanes next to the
road are often only a painted strip that cars touch in normal driving. Off-map corners and corners only on a
crosswalk still fail. Strict follows Lanelet2's rules literally; paved asks only whether the car left the road.

### Lanelet compliance

Each corner is walked along its points through the vehicle routing graph `routing.RoutingGraph(map, rules)`. Only
lanelets that vehicles may use count. Each point is

- **valid**: the first point in a vehicle lanelet, or a point whose vehicle lanelets intersect the *acceptable set*
  of the previous such point;
- **non-consecutive**: in none of the acceptable lanelets (across a solid line, into the opposite direction), or only
  on non-vehicle lanelets (bicycle lane, crosswalk);
- **off-map**: in no lanelet.

The acceptable set is the point's own lanelets plus every lanelet within 3 hops, one hop being any of

```python
graph.following(ll, withLaneChanges=True)   # successors and the lane changes the marking allows (dashed line)
graph.previous(ll, withLaneChanges=True)    # predecessors
graph.adjacentLeft(ll), graph.adjacentRight(ll)   # only across a type=virtual boundary
```

Three hops absorb skipped lanelets (urban lanelets are often 2–4 m long; a 0.2 s step at 14 m/s is 2.8 m).
Predecessors are included because on roads mapped in both directions sub-metre map noise can put the trajectory
into the lanelet of the opposite direction. Virtual boundaries split one physical lane and are not markings, so
crossing them is always allowed. Each point in a vehicle lanelet defines the next acceptable set (a single jump is
counted once and the walk continues from there); off-map and non-vehicle-only points keep the previous one. A
keyframe fails at the first point that is not valid. Every point that fails strict drivable compliance is not valid
either, and solid lines fail in addition, so lanelet compliance is the strictest of the three.

### Centreline distance

For the predicted point at 3 s (the centre, not the corners), the distance to the nearest centreline among the 5
nearest vehicle lanelets:

```python
near = geometry.findNearest(vehicle_lanelets.laneletLayer, p, 5)   # lanelets with rules.canPass only
d    = min(geometry.distanceToCenterline2d(ll, p) for _, ll in near)
```

It is the median over keyframes, in metres, and not a pass/fail check. A small distance means the path ends near
*some* lane's centre, not necessarily the right one (overlapping lanelets at intersections offer several).

### Output and differences to the paper

`--out` writes, per keyframe, the first failure time of each check (`null` if compliant up to 3 s) and the
centreline distance at 3 s, so curves over the horizon can be drawn from it. The KITScenes paper called the
compliance metrics "survival" and reported strict drivable compliance only, scored each model at its own rate, and
its lanelet check and centreline distance also used non-vehicle lanelets; these differences change the paper's
numbers by up to about one point and a few centimetres.

## Collision

`collision_free_3s`: the share of keyframes (%) in which the predicted vehicle box does not hit an obstacle of the
recorded scene up to 3 s. It needs the [kitscenes API](https://github.com/KIT-MRT/kitscenes) and the dataset's
`lidar_top` sweeps (`pip install ".[collision]"`, then `--collision` with `--root` or `$KITSCENES_ROOT`;
`--workers N` reads the sweeps in parallel; [`collision.py`](../src/kitscenes_e2e_eval/collision.py)).

**Non-reactive log replay.** At every grid time t the predicted box is placed into the scene as it was recorded at
t: the top-lidar sweep of frame keyframe + 10 t, in the base frame of the recording vehicle at that frame (from the
reference trajectory). The other road users move as recorded and do not react to the prediction. A prediction that
is slower than the recorded drive can therefore be hit from behind by the vehicle that followed the recording car;
this counts as a collision too, and the output gives the direction of each collision so that such cases can be
separated.

### Setup

- **Time grid, footprint, heading:** as for the map compliance (5 Hz from the keyframe, 0.2 … 3.0 s; the
  5.40 × 1.95 m box; heading from the previous 5 points). The predicted point and heading are transformed into the
  base frame of the recording vehicle at the same time (full 3-D pose; the point lies on the keyframe's ground plane).
- **Obstacles.** The sweep is motion-compensated to the frame time (kitscenes API, `deskew=True`, with the
  orientation of the evaluation set, `meta.orientation`). Returns off the recording vehicle's own body are dropped
  first, in the sweep as measured (deskewing would move them out of its box). Points between 1.5 m below and the
  height of the top lidar (about 0.55–2.05 m above the road) count: lower ones are road, higher ones overhanging
  (branches, signs, bridges). They are counted in 0.25 × 0.25 m cells aligned with the base frame; a cell with at
  least 3 points is occupied, except inside the recording vehicle's own box.
- **Keyframe score.** A keyframe collides at the first grid time at which the centre of an occupied cell lies inside
  (or on the edge of) the predicted box. Its direction: `frontal` if all colliding cells are ahead of the box centre,
  `rear` if all are behind it, `mixed_or_side` otherwise. The recorded drives are collision-free in all 483
  keyframes.

### Run time and cache

Reading and motion-compensating the 15 sweeps of a keyframe takes about 15 s (about 2 CPU hours for the 483
keyframes; `--workers 24` brings it to about 6 minutes). The occupancy layers depend only on the recorded scene, not
on the predictions, so `--collision-cache [DIR]` stores them (default `~/.cache/kitscenes-e2e-eval/collision`):
the first run computes and writes the missing ones, later runs read them, and then need neither the sweeps nor the
kitscenes API. The results are identical with and without the cache. Each keyframe is one compressed `.npz` with
the occupied cell indices (about 175 kB, 84 MB for the evaluation set), in a subfolder per parameter set (height band,
cell size, points per cell, vehicle box, dataset release, orientation; listed in its `params.json`). Changing a
parameter therefore uses a new subfolder; after updating the kitscenes API, delete the cache to recompute it.

### Output and differences to the paper

`--out` writes, per keyframe, `first_collision_s` (`null` if collision-free up to 3 s) and `direction`, and the
summary counts the collisions by direction. A missing sweep is skipped and listed in `unchecked_s`.

The KITScenes paper scored each model at its own rate (a 2 Hz model at 6 instead of 15 times), took the box
heading from a window of 5 prediction steps (2.5 s at 2 Hz, 1 s at 5 Hz) with a forward bias in the first steps,
and only considered obstacles within 25 m to the side. Run in the paper's convention, this implementation
reproduces the paper's collision-free rates of all twelve models exactly; with the common grid and heading they
change by −1.7 to +0.8 points (most for the 2 Hz models UniAD and DMAD, which are now checked as often as the others).
(The paper's appendix describes the occupancy as built from the keyframe sweep; it is built from the sweep at each
time step, as described here.)
