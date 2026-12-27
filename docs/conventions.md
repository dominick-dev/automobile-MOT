# Coordinate, Unit, and Timing Conventions

This document is the contract every stage of the pipeline is written against.
Each convention was checked against the dataset's own fields on all 155
RadarScenes sequences available locally, using
`python/analysis/check_conventions.py`. Rerun that script when adding a
dataset or changing anything below.

## Quick reference

| Quantity        | Convention                                                        |
|-----------------|-------------------------------------------------------------------|
| Car frame       | Right-handed, x forward, y left, meters, origin at ego reference point |
| Sequence frame  | Fixed to the world, arbitrary origin. Holds all tracking state    |
| Angles          | Radians, counterclockwise-positive, zero along +x                 |
| Radial velocity | m/s, negative = approaching                                       |
| Time            | `int64` µs inside the Source and FrameAssembler; `double` seconds from the first radar timestamp in every released frame and downstream |
| Ego pose        | Linearly interpolated at each detection's own timestamp           |
| Frames          | Fixed 75 ms bins from t = 0                                       |
| Pose boundary   | A frame is processed only if its whole window has odometry coverage |
| Input           | Replayed in timestamp order as sensor scans and odometry samples; a frame is released once odometry reaches its end |
| Static/moving   | Moving if \|`vr_comp`\| > 0.3 m/s; static detections are dropped    |
| Clustering      | DBSCAN per frame on sequence-frame position: eps 2.5 m, min_pts 2 (counting the point itself), no velocity gate |
| Tracking        | Constant-velocity Kalman filter in the sequence frame, predicted to the frame timestamp; settings under "Tracking" |

## Design decisions

The main choices and why we made them. The sections below have the details.

**Pipeline**

- **Track in the sequence frame, not the car frame.** In the car frame,
  everything appears to swerve when the ego turns, and a constant-velocity
  model breaks.
- **Compute positions and compensated Doppler ourselves.** The dataset has
  both, but a real car wouldn't. We use its values only to check ours.
- **Replay recordings like live sensors.** Each stage gets one message or
  frame at a time, so nothing can peek at the future.
- **75 ms frames.** Each radar scans about every 73.5 ms, so a frame usually
  holds one scan from each.
- **Keep labels out of the pipeline.** Only `eval` reads them, through a
  library the tracker never links to.

**Detections and clusters**

- **Drop anything under 0.3 m/s.** That removes 93% of static points. Going
  higher starts to lose pedestrians.
- **Cluster on position only.** Also requiring similar speeds split vehicles
  apart and barely reduced merging.
- **Two points make a cluster.** One lets in far too much clutter, and three
  doubles the objects we miss.

**Tracker**

- **Match all tracks and clusters at once** (Hungarian algorithm). Taking the
  closest pair first can leave another track with a bad match or none.
- **Penalize uncertain tracks when matching.** Otherwise a new track with a
  huge search area can steal a cluster from an established one.
- **Confirm slowly, at 6-of-7.** At 4-of-5, clutter that got confirmed and then
  coasted was our biggest source of errors. Being stricter costs some recall
  and finds objects about 8 frames later.
- **Use Doppler to correct velocity.** It gives a new track a good speed right
  away, which cut false tracks by 24%. Also using it to reject matches or
  confirm tracks added nothing, so we left that out.

**Scoring**

- **Tune on MOTA, but watch recall and delay.** Stricter settings can raise
  MOTA while finding fewer objects, later.
- **Leave `validation` alone until the end,** so the final score isn't on
  sequences we tuned the tracker on. The early motion, clustering and tracker
  analysis did use all 155 sequences, so it isn't completely unseen.

## Two frames, two jobs

- **Car frame**: attached to the ego vehicle; moves and rotates with it.
  Used for raw detection geometry, since sensor mounting is defined here.
- **Sequence frame**: attached to the ground; never moves. Used for all
  tracking state: clustering, prediction, association, and the Kalman filter.

Tracking cannot happen in the car frame. The car frame accelerates and
rotates whenever the ego does, so an object moving at constant velocity in
the world does not move at constant velocity in the car frame whenever the ego
brakes or turns. A constant-velocity motion model is only valid in a frame
where constant velocity means constant velocity, which is the sequence frame.

This remains causal and realistic: it requires only the ego's own odometry,
which a real vehicle has in real time. No ground truth or future information
is involved.

```
detection (sensor frame: range, azimuth, own timestamp)
  -> car frame       fixed rigid transform from sensor mounting
  -> sequence frame  ego pose interpolated at the detection's own timestamp
  -> clustering, tracking and output, in the sequence frame
```

The pipeline computes sequence-frame positions itself from car-frame
positions and odometry. The dataset's `x_seq`, `y_seq`, and `vr_compensated`
fields are used only as test oracles, never as pipeline inputs. This keeps the
pipeline portable to datasets that don't provide them, and avoids values the
dataset leaves undefined (see "Dataset anomalies").

## Car frame

- **+x** forward, **+y** left, meters.
- **Origin**: the ego vehicle's reference point. The sensors are mounted
  3.66–3.86 m ahead of it, consistent with a rear-axle origin; this is
  inferred from the mounting table, not verified directly.
- Ego-motion formulas below assume no sideways velocity at the origin
  (no sideslip), a good approximation at the rear axle.

```
               +x (forward)
                ^
                |
   +y <---------o  ego reference point
   (left)
```

**Verification**: car-frame positions, transformed by interpolated ego pose,
reproduce the dataset's `x_seq`/`y_seq` to 1.2 mm median and 11.5 mm p99,
pooled across all sequences (per-sequence p99 between 0.3 and 19 mm). An error
in handedness or yaw sign would produce errors of meters.

## Sequence frame

RadarScenes' fixed world frame (`x_seq`, `y_seq`, `yaw_seq`). The origin is
arbitrary and is not the ego's starting point: `sequence_1` begins with the
ego at (-142.77, -213.88). Coordinates reach hundreds of meters, so pipeline
code stores them as `double`.

Track velocity is the derivative of sequence-frame position: the object's
over-ground velocity, with a single unambiguous meaning. (In the car frame,
"velocity" could mean the derivative of car-frame coordinates, the object's
velocity expressed in rotating car axes, or velocity relative to the ego.
These differ whenever the ego turns.)

**Output** is each confirmed track's position and over-ground velocity in this
frame. Every `TrackFrame` also carries the ego pose, for converting to the car
frame if needed.

## Sensor mounting

From `sensors.json` at the dataset root, keyed by `sensor_id`. The same file
applies to every sequence.

| sensor_id | x (m) | y (m)  | yaw (rad) |
|-----------|-------|--------|-----------|
| 1         | 3.663 | -0.873 | -1.484    |
| 2         | 3.860 | -0.700 | -0.436    |
| 3         | 3.860 |  0.700 |  0.436    |
| 4         | 3.663 |  0.873 |  1.484    |

Detections arrive in sensor-frame polar coordinates. `azimuth_sc` is
counterclockwise-positive, like every other angle:

```
az_car = azimuth_sc + sensor_yaw
x_car  = sensor_x + range_sc * cos(az_car)
y_car  = sensor_y + range_sc * sin(az_car)
```

**Verification**: reproduces the dataset's `x_cc`/`y_cc` to under 0.01 mm in
every sequence.

## Radial velocity and ego-motion compensation

`vr` is a radial velocity: the rate of change of range along the line of
sight, not a 2D vector. **Negative means approaching.**

Compensation removes the ego's own motion along the line of sight, leaving
the object's over-ground velocity along that line (about 0 for stationary
objects). With `vx` and `yaw_rate` interpolated from odometry at the
detection's own timestamp, the velocity of the sensor's mount point is:

```
sensor_vx = vx - yaw_rate * sensor_y
sensor_vy =      yaw_rate * sensor_x

vr_compensated = vr + sensor_vx * cos(az_car) + sensor_vy * sin(az_car)
```

The pipeline implements this itself; the dataset's `vr_compensated` is its
test oracle.

**Verification**, two independent ways:

- Against the dataset's `vr_compensated`: 0.0006 m/s median and 0.013 m/s p99
  pooled, at most 0.026 m/s p99 in any sequence, consistent with `float32`
  rounding.
- Against ground-truth labels, without using `vr_compensated` at all: for
  points labeled static (`label_id` 11), the formula leaves a median residual
  of 0.045 m/s. A reversed sign convention would leave residuals of meters per
  second.

Where the ego's line-of-sight speed exceeds 1 m/s, 98% of static-labeled
points have raw `vr` of the expected sign. The remaining 2% are points labeled
static whose Doppler indicates motion above 1 m/s, most likely mislabels or
multipath reflections. This sign test understates how many static points a
Doppler threshold lets through; see "Static/moving split".

## Timing

- **Raw timestamps** in both tables are `int64` microseconds on an arbitrary
  per-sequence epoch. They stay integer inside the Source and the
  FrameAssembler, so binning and comparison use exact integer arithmetic.
- **t = 0** is the earliest `radar_data` timestamp in the sequence. Odometry
  timestamps use the same offset. In every sequence odometry starts before
  the radar, so early odometry samples have negative times; they serve only
  as interpolation endpoints.
- **From frame release onward**, time is `double` seconds from t = 0. The
  FrameAssembler converts once, as `(t_us - t0) / 1e6` with the subtraction
  done in integers, when it builds a frame. Double precision is ample: timestamps up to a few hundred seconds at
  microsecond resolution need about 9 significant digits of double's 15–16.
- **Rationale**: integer microseconds invite unit-mixing bugs at every `dt`
  computation. One unit everywhere keeps physics code consistent.

## Sensor timing

The four radars are not synchronized. A `radar_data` timestamp almost always
holds one scan from one sensor; three times in the dataset (`sequence_34`,
`_37`, `_128`) two sensors share a timestamp, with each sensor's rows
contiguous. Each sensor free-runs at about 13.5 Hz (period
about 73.5 ms), about 54 Hz combined. Odometry at 100 Hz is therefore about
1.9x the combined radar rate, or 7.4x any single sensor.

Sensors miss scans. Across all sequences:

- Most sequences have a maximum per-sensor interval of 77–83 ms.
- Many contain intervals of about 145–160 ms or about 220 ms: one or two
  missed scans.
- Two sequences contain a long single-sensor dropout: `sequence_98`, sensor 2
  silent for 1.89 s from t = 85.2 s; `sequence_144`, sensor 3 silent for
  1.88 s from t = 74.5 s. About 25 frames each.

No stage may assume all four sensors contribute to a frame. A track seen only
by a silent sensor has to coast. That covers a few missed scans, but not the
two long dropouts, where the track is deleted and starts again.

## Frame construction

Frames are fixed, contiguous, half-open bins on the t = 0 timeline, so frame
boundaries are deterministic and identical on every run:

```
W = 75 ms
frame k covers        t in [k*W, (k+1)*W)
frame k's timestamp   (k + 0.5) * W
detection at t is in  frame floor(t / W)
```

Per-sensor occupancy is usually one measurement per frame, not always.
Averaged across all sequences, 0.66% of (frame, sensor) pairs have no
measurement and 1.32% have two. Neither is special-cased; clustering consumes
whatever a frame contains. Detections with identical timestamps fall in the
same frame and need no special handling.

A frame is processed only if its entire window lies within odometry coverage,
so every detection in it has bracketing odometry samples. Radar never starts
before odometry, but extends 105–173 ms past the end of odometry in every
sequence, so the last 2–4 frames of each sequence are dropped. Extrapolating
instead would produce wrong poses precisely where nothing can check them: in
`sequence_1`, the dataset's own values for its final scan disagree with
interpolation by about 1.7 m.

The pipeline applies this rule causally; see "Replay model".

## Replay model

The pipeline consumes a recording the way it would consume live sensors: one
message at a time, in time order, with no access to anything later. The
interfaces enforce this, so no stage can look ahead by accident.

```
radar_data.h5 -> Source          emits one message per next() call
              -> FrameAssembler  releases one completed frame at a time
              -> geometry -> motion -> clustering -> tracking
```

**Source.** Reads the `radar_data` and `odometry` tables into memory, one
HighFive `read` call each, then merges them with one cursor per table. Each
`next()` compares the timestamps at the two cursors and returns the earlier
as one of two messages (a `std::variant`):

- `Scan`: all consecutive `radar_data` rows sharing a timestamp and
  `sensor_id`, i.e. one sensor's full scan. Never a single detection.
- `OdometrySample`: one `odometry` row.

On equal timestamps the radar scan goes first, so a frame's last detections
arrive before the odometry sample that closes it. Checks happen as messages
are emitted, as a live stream would require: a timestamp that goes backwards
within either table is an error.

**FrameAssembler.** Buffers scans into their frame and keeps recent odometry.
Frame k covers `[t0 + k*W, t0 + (k+1)*W)` in raw µs and is released when an
odometry sample with timestamp `>= t0 + (k+1)*W - 1` (the window's last
microsecond) arrives. If no odometry sample is at or before the window start,
the frame is discarded instead of released. Frames are released or discarded
in index order, including empty ones, so tracks can coast through them. A
released frame carries its detections plus the odometry samples from the
last one at or before its start through the first one at or after
`t0 + (k+1)*W - 1`, enough to interpolate every detection's pose. A scan
timestamped before the current window's start arrived after its frame was
decided and is an error. At end of stream, frames still waiting are
discarded.

This reproduces the batch rule under "Frame construction": the assembler
must drop the same frames per sequence as `check_conventions.py` reports.

**Time.** `t0` is the first radar message's timestamp. The source and
assembler work in raw `int64` µs; times become `double` seconds from `t0`
when a frame is released.

**Driver loop.** `pipeline()` in `src/pipeline.cpp`, shared by `run` and
`eval`. Single-threaded and deterministic, so evaluation is reproducible:

```cpp
while (auto msg = source.next()) {
    assembler.push(std::move(*msg));
    while (auto raw = assembler.pop_ready()) {
        auto moving = classify_motion(process_geometry(*raw, sensors), cfg.motion_cfg);
        auto clusters = cluster_detections(std::move(moving), cfg.cluster_cfg);
        info.frames.push_back(tracker.process(clusters));
    }
}
```

**`scenes.json`** isn't used. It's an index built after recording, and
`radar_data.h5` already has everything the pipeline needs.

**Limitation.** The dataset records when each measurement was taken, not when
it arrived, so replay assumes zero transport delay.

## Ego pose lookup

Ego pose at any timestamp is linearly interpolated between the two bracketing
odometry samples. Yaw is interpolated the short way around, so a wrap near ±π
does not produce a spurious full rotation.

**Verification**: interpolation reproduces the dataset's `x_seq`/`y_seq` to
1.2 mm median. Nearest-sample lookup is worse in every moving sequence
(10–50 mm median, growing with ego speed), which indicates the dataset itself
was built from interpolated poses.

## Target-motion skew

Placing each detection with the ego pose at its own timestamp removes the
ego's motion exactly. It does not remove the **object's** own motion during
the frame window. Detections of one object, taken at different moments
within a frame, land where the object was at each of those moments.

The spread is the object's over-ground speed times the time span. Relative to
the frame timestamp, a detection can be up to 37.5 ms early or late; across a
full frame, up to 75 ms apart. For a car at 30 m/s, that is up to about 2.25 m
of spread within one frame. Clustering thresholds must tolerate it.

This is partly correctable. Each detection's `vr_compensated` is the object's
velocity along the line of sight, so each point can be moved along its line of
sight by `vr_compensated × (t_frame − t_detection)`. That removes the radial
part of the spread, which dominates for objects ahead or behind; only the
tangential part remains. We don't do this, since the clustering distance of
2.5 m already covers the spread at 30 m/s.

## Static/moving split

A detection counts as moving if |`vr_comp`| > 0.3 m/s. Everything else is
dropped before clustering.

The number comes from the ground-truth labels on all 155 sequences. Labels are
only used offline to pick it, the pipeline never sees them.

| τ (m/s) | Static points kept | Vehicles lost | Pedestrians lost |
|---------|--------------------|---------------|------------------|
| 0.1     | 23%                | 0.4%          | 2%               |
| 0.3     | 7%                 | 1.2%          | 7%               |
| 1.0     | 4%                 | 4.5%          | 38%              |

"Lost" means an object has no detection above τ in a 75 ms frame.

0.3 sits just above the noise on static points. With the ego moving, 90% of
them read under 0.3 m/s. Go lower and static leakage climbs fast. Go higher
and it barely improves, while slow movers, mostly pedestrians, start to
disappear.

The threshold is fixed. Leakage jumps from 2% with the ego stopped to 7–10%
once it moves, but it doesn't keep growing with speed, and range and azimuth
show no clear trend. Scaling τ by any of them doesn't help.

Most of what leaks through can't be fixed here. With the ego above 5 m/s,
about 5% of static points read above 1.5 m/s, some as high as ±30 m/s, so no
Doppler threshold removes them. After the split, false movers outnumber real
ones a bit more than 2 to 1. They are mostly isolated, though: in a sample of
moving-ego sequences, about a quarter had two or more kept neighbors within
2.5 m, against 88% of real movers. The clustering's minimum-points rule removes
about half of them across all sequences; the tracker has to handle the rest
(see "Clustering").

## Clustering

Each frame's moving detections are clustered on their own with DBSCAN, on
sequence-frame position only. Detections within eps = 2.5 m (inclusive) are
neighbors; a core point has at least min_pts = 2 detections within eps,
counting itself. A non-core detection within eps of a core point joins the
cluster of its nearest core point, ties going to the core point earlier in the
frame's detection list, so results never depend on processing order.
Detections that end up in no cluster are noise and are dropped. A cluster's
position is the mean of its detections' positions.

Values come from `python/analysis/cluster_analysis.py` on all 155 sequences;
labels are only used offline to pick them. An object is **whole** if all its
points land in one cluster and **missed** if all are noise.

| eps (m) | min_pts | Vehicles whole | Vehicles missed | Pedestrians missed | Clusters merging 2+ objects | False clusters per real one |
|---------|---------|----------------|-----------------|--------------------|-----------------------------|-----------------------------|
| 2.0     | 2       | 66%            | 14%             | 25%                | 1.6%                        | 1.7                         |
| 2.5     | 1       | 88%            | 0%              | 0%                 | 0.6%                        | 7.5                         |
| **2.5** | **2**   | **77%**        | **13%**         | **23%**            | **2.2%**                    | **1.9**                     |
| 2.5     | 3       | 65%            | 27%             | 43%                | 4.0%                        | 1.0                         |
| 3.0     | 2       | 83%            | 12%             | 21%                | 2.8%                        | 2.1                         |

- **eps:** 2.5 m is where vehicle splitting levels off (the largest gap
  inside a vehicle is under 2.8 m in 90% of frames). Beyond it merging keeps
  rising, since different objects come within 1.7 m of each other in 10% of
  frames. 3.0 m is also defensible.
- **min_pts:** 2 drops almost exactly the objects seen by one detection in
  that frame (13% of vehicle frames, 28% of pedestrian), which the tracker
  coasts through. 3 doubles the losses.
- **No velocity gate:** requiring neighbors to have similar `vr_comp` (tested
  at 1–4 m/s) cuts vehicles kept whole to 56–62% and barely reduces merging.
  Nearby objects usually move alike (median difference 0.45 m/s), while about
  5% of nearby pairs on one object differ by around 30 m/s, likely wheel
  micro-Doppler or velocity ambiguity (not confirmed). For the same reason, a
  cluster's radial velocity is the median of its `vr_comp`, not the mean.
- **Cluster time:** the mean of its detections' timestamps. A cluster's
  detections span up to 75 ms and its centroid sits near where the object was
  at their mean time; stamping it at the frame time instead would misplace a
  30 m/s car by up to about 1 m. The frame time stays on the frame.
- **Neighbor search:** a frame holds 58 detections on average and 1,600 at
  most, so comparing every pair is fast enough.
- **Most clusters are false:** about two per real one, from leaked static
  points that sit near each other. Clustering can't remove them; track
  confirmation (seen over several frames) has to.

## Tracking

The starting values came from `python/analysis/tracker_analysis.py` on all 155
sequences, and the results below are from it. It rebuilds the pipeline's
clusters in Python, matching the C++ output to within 0.1 percentage points,
and uses labels only to score. The values were then tuned with `eval` (see
"Scoring").

An average frame has 8.5 clusters: 5.6 hold only leaked static points and 2.9
hold a real object. The tracker's main job is not confirming the false ones.

### Confirmation

A track is tentative until matched in M of its first N frames (M-of-N). The
analysis follows a crude track from every cluster for 8 frames: nearest
cluster in the gate, 40 m/s × elapsed + 1 m before it has a velocity, a fixed
radius R1 around a constant-velocity prediction after.

| Rule (R1 = 2 m) | Real starts confirmed | False starts confirmed | False confirmations / frame | Real: frames to confirm p50 / p90 |
|-----------------|-----------------------|------------------------|-----------------------------|-----------------------------------|
| 3-of-5          | 83%                   | 27%                    | 1.53                        | 2 / 3                             |
| 4-of-5          | 73%                   | 11%                    | 0.59                        | 3 / 4                             |
| 5-of-6          | 68%                   | 6%                     | 0.36                        | 4 / 5                             |

- **M-of-N alone can't remove false tracks.** Clutter is dense enough for a
  false track to hop between leaked clusters for several frames. Stricter
  rules mostly add delay, since a real object whose start fails gets a new
  start next frame.
- **The gate matters as much as the rule.** At 4-of-5, R1 = 1 m confirms 3%
  of false starts and 3 m 20%. False tracks start at the first match, where
  the velocity is unknown and the gate is large.
- **Doppler separates false tracks; speed doesn't.** Hopping gives false
  tracks made-up speeds (median 13.6 m/s vs 5.7 real), so "drop stationary
  tracks" fails. The gap between predicted and measured Doppler is 2.0 m/s
  median for real tracks and 6.5 m/s for false ones.
- The crude tracks have fixed gates and no competition for clusters, so these
  numbers only compare rules with each other. We started at 4-of-5, and
  tuning the real tracker moved it to 6-of-7.

### Coasting and deletion

| Class       | Missed-frame gap p99 | Clustered in < 3 frames | Never clustered |
|-------------|----------------------|-------------------------|-----------------|
| vehicle     | 3                    | 4.9%                    | 2.3%            |
| two-wheeler | 4                    | 12.8%                   | 2.6%            |
| pedestrian  | 7                    | 16.7%                   | 8.3%            |

A track is deleted on its 6th miss in a row, so it can coast for 5 frames
(375 ms). That covers 99% of vehicle gaps. Objects clustered in fewer than M
frames can never be confirmed, so clustering limits how high recall can go.

### Noise

Single-object clusters vs a reference trajectory (quadratic fit through the
object's all-points centroid). σ is from the median absolute deviation;
radial is along the line of sight from the ego, tangential across it.

| Class       | Position σ radial / tangential | Doppler σ | Acceleration p90 | Speed p99 / max |
|-------------|--------------------------------|-----------|------------------|-----------------|
| vehicle     | 0.25 / 0.21 m                  | 0.60 m/s  | 3.1 m/s²         | 22 / 44 m/s     |
| two-wheeler | 0.12 / 0.09 m                  | 0.30 m/s  | 2.4 m/s²         | 12 / 29 m/s     |
| pedestrian  | 0.10 / 0.15 m                  | 0.27 m/s  | 1.1 m/s²         | 2.5 / 17 m/s    |

- **Fragments are much worse:** 2.4 m radial σ for part-vehicle clusters
  (8.5 m p99 overall), and a split vehicle can confirm a duplicate track.
- **Tangential error grows with range**, e.g. pedestrians 0.11 m at 0–20 m to
  0.40 m beyond 80 m.
- **Doppler:** `vr_comp` equals velocity projected on the unit vector from the
  ego to the cluster (the opposite sign fits 10–35× worse). It's about 10×
  more precise than a one-frame two-point velocity (≈ 4.7 m/s), but heavy
  tailed (vehicle p99 31 m/s), so it needs its own gate.
- **Acceleration** is from a 2 s fit; a 1 s fit reads about 2.5× higher from
  centroid jitter. The pipeline has no class labels, so one process noise,
  sized for vehicles, covers all classes.
- **Prediction time:** a cluster's time is within 35.5 ms (p99) of the frame
  timestamp, 0.5 m of travel at p99, so tracks are predicted to the frame
  timestamp.

### Settings

The values in `config/default.json`:

| Setting      | Value                                                              |
|--------------|--------------------------------------------------------------------|
| Model        | Constant velocity, [x, y, vx, vy] in the sequence frame; σa = 5 m/s² |
| Measurement  | Position σ ≈ 0.3 m per axis; squared Mahalanobis gate of 7.5       |
| New track    | Position from the cluster; velocity 0 with σ ≈ 10 m/s, then corrected by its Doppler |
| Association  | One-to-one (global nearest neighbour)                              |
| Confirmation | 6-of-7 (tuned, see "Scoring"); deleted on the second miss          |
| Deletion     | After 6 missed frames in a row                                     |
| Doppler      | Corrects the velocity after each position update; σ = 1 m/s, ignored beyond 3σ |

## Latency

Batching into 75 ms frames means a frame can be processed only after its
window closes: its earliest detection waits up to 75 ms. Interpolating ego
pose also requires the odometry sample after each detection, adding up to one
odometry interval (about 10 ms); the replay model releases a frame at exactly
this point. Where within the window the frame is stamped
changes the reported time, not when the frame becomes available.

This is acceptable for the current offline, accuracy-scored goals. If onboard
latency becomes an optimization target, the options are shorter windows, or
processing each sensor scan as it arrives with asynchronous filter updates.

## Dataset anomalies

- **Undefined pose-dependent fields at sequence ends.** In sequences 149–157,
  the last 718–1061 detections have NaN `x_seq`, `y_seq`, and
  `vr_compensated`: the three fields that require an ego pose. In five of
  them (150, 151, 152, 154, 156), 84–180 of those rows fall just inside
  odometry coverage, so the dataset's valid-pose window ends one or two scans
  before its last odometry sample. Raw fields are finite in every sequence.
  The pipeline is unaffected because it computes these values itself; tests
  and evaluation must skip non-finite oracle values. All nine sequences are
  stationary-ego recordings.
- **Stationary-ego sequences.** 39 sequences never exceed 2 m/s of ego speed.
  They exercise tracking with a stationary ego but not ego-motion handling.
  Regression sets should include both kinds deliberately.
- **Static points with moving Doppler.** About 2% of static-labeled points
  have raw `vr` of the wrong sign, and with the ego above 5 m/s about 5% read
  above 1.5 m/s after compensation. Mislabels or multipath, evaluation should
  expect them (see "Static/moving split").
- **Missing sequences.** Radar data for sequences 5, 68 and 158 is missing
  locally, leaving 155 of the 158 published.

## Run mode vs. eval mode

RadarScenes' label fields (`track_id`, `uuid`, `label_id`) are ground truth,
produced offline with camera footage and future frames, so a causal tracker
cannot use them. `label_id` 11 is the static-environment class.

- **Run mode** reads detections into `Measurement`, which has no label fields.
  HDF5 never copies those bytes into the process, which makes the separation
  structural rather than a filter that could be bypassed.
- **Eval mode** runs the same pipeline, then reads the labels separately in
  `src/eval` to build the ground truth and score the tracks.

### Ground truth

`src/eval/truth.cpp` turns the labels into each object's position in every
frame. It is built as `rt_eval`, a library the pipeline never links to.

- **Frames** are numbered like the pipeline's, from the first radar point of
  any kind, static included, so `frame_idx` matches the tracker's output.
- **Position** is the mean `x_seq`, `y_seq` of the object's points in that
  frame, before any motion filter. Static and non-finite points are skipped.
- **Gaps** of up to 10 frames (0.75 s) are filled with a straight line and
  marked `filled`, so coasting through them isn't penalized. That covers 99.7%
  of gaps, typically within 0.3 m. Longer gaps stay empty, and nothing is
  filled before an object's first frame or after its last.

### Scoring

`src/eval/metrics.cpp` pairs tracks with real objects in each frame, one to
one and at most 2 m apart. Pairs carry over from the previous frame while they
stay within 2 m, so two close objects don't swap tracks over noise.

- Any track left without an object is false, even if it's a second track on
  the same car.
- An id switch is when an object is found by a different track than last time,
  even after a gap.
- MOTA is 1 − (missed + false + id switches) / object positions. It goes
  negative when there are more mistakes than objects.
- To combine sequences, add up the counts first. Don't average the results.

Tune on the `train` sequences and save `validation` for the final score.

Results so far, all 129 training sequences:

| Version           | Recall | False / frame | Id switches | Frames to find | MOTA  |
|-------------------|--------|---------------|-------------|----------------|-------|
| 4-of-5, position  | 66.3%  | 1.79          | 10,663      | 14.6           | 0.195 |
| 5-of-5, position  | 59.7%  | 0.74          | 6,715       | 20.6           | 0.400 |
| 5-of-5 + Doppler  | 59.1%  | 0.57          | 5,540       | 22.0           | 0.440 |
| 6-of-7, retuned   | 59.4%  | 0.53          | 4,915       | 22.8           | 0.453 |

With 4-of-5, too much clutter got confirmed and then coasted. 6-of-7 is
stricter but allows one miss, so objects that flicker still get through. The
last row also has a tighter match gate and more acceleration noise.

Doppler is only used to correct the velocity. We also tried it for rejecting
matches and for confirming tracks, but neither added anything on top.
