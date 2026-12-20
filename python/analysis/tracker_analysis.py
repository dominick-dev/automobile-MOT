"""Measure what the tracker has to work with: the numbers behind its starting settings.

Frames and clusters are the pipeline's: fixed 75 ms bins from the first radar timestamp, kept only
when the whole window has odometry coverage, motion filter |vr_compensated| > min_moving_vr, then
DBSCAN with the eps and min_pts from config/default.json (the same DBSCAN as
cluster_analysis.py). As there, the dataset's x_seq, y_seq and vr_compensated stand in for the
pipeline's own values, which match them to millimeters (see docs/conventions.md). A cluster is
the mean time and position of its points and the median of their vr_compensated, like the
pipeline's. Labels are used here only to score; the pipeline never sees them.

  1. Confirmation: from every cluster, follow a simple nearest-neighbour track forward for 8
     frames and record which frames it finds a cluster in. M-of-N confirmation rates for tracks
     started on false (static-only) clusters vs real ones, for three gate sizes.
  2. Coasting: for each real object, gaps between the frames in which it is clustered.
  3. Measurement noise: single-object cluster position and Doppler vs a reference trajectory
     (a quadratic fit through the object's all-points centroid over about 1 s).
  4. Process noise: object speed and acceleration from the reference trajectory.
  5. Cluster time vs frame time.

The simple tracks in part 1 are deliberately crude (fixed gates, a two-point velocity, no
competition between tracks for a cluster), so compare rules against each other rather than
reading the rates as what the real tracker will do.

Usage:
  python tracker_analysis.py                  # all sequences
  python tracker_analysis.py sequence_1 ...   # specific ones
"""

import json
import sys
from collections import defaultdict
from multiprocessing import Pool

import h5py
import numpy as np

import cluster_analysis as ca

with open(ca.REPO / "config/default.json") as f:
    _CFG = json.load(f)
MOVING_MPS = _CFG["MotionConfig"]["min_moving_vr"]
EPS_M = _CFG["ClusterConfig"]["eps_m"]
MIN_PTS = _CFG["ClusterConfig"]["min_pts"]

W_S = ca.WINDOW_US / 1e6
NLOOK = 8                  # frames followed, counting the start frame
VMAX, MARGIN = 40.0, 1.0   # before a track has a velocity, gate = VMAX * elapsed + MARGIN
R1S = (1.0, 2.0, 3.0)      # once it has one: fixed radius around the prediction, meters
HALF = 7                   # reference fit window, +-7 frames (about 1 s)
HALF_LONG = 13             # longer window (about 2 s) for a smoother acceleration estimate
BIG = 1 << 32              # packs (a, b) into one int64 key as a * BIG + b
CLASS_NAMES = ca.CLASS_NAMES


def load(seq_dir):
    """All rows of one sequence, plus the pipeline's frame index and coverage per row."""
    with h5py.File(seq_dir / "radar_data.h5", "r") as f:
        d = f["radar_data"]
        t = d["timestamp"][:]
        x = d["x_seq"][:].astype(np.float64)
        y = d["y_seq"][:].astype(np.float64)
        vr = d["vr_compensated"][:].astype(np.float64)
        tid, lab = d["track_id"][:], d["label_id"][:]
        odo = f["odometry"][:]
    t0 = t.min()
    k = (t - t0) // ca.WINDOW_US
    k_all = np.arange(k.max() + 1)
    start = t0 + k_all * ca.WINDOW_US
    covered = (odo["timestamp"].min() <= start) & (odo["timestamp"].max() >= start + ca.WINDOW_US - 1)
    _, obj = np.unique(tid, return_inverse=True)
    obj = np.where(lab == ca.STATIC_LABEL, -1, obj)
    # ego position at each frame's timestamp, for the line of sight
    t_odo = (odo["timestamp"] - t0) / 1e6
    ft = (k_all + 0.5) * W_S
    ego = np.stack([np.interp(ft, t_odo, odo["x_seq"]), np.interp(ft, t_odo, odo["y_seq"])], 1)
    return dict(k=k, ts=(t - t0) / 1e6, x=x, y=y, vr=vr, obj=obj, cls=ca.LABEL_TO_CLASS[lab],
                covered=covered, ego=ego)


def build_clusters(ds):
    """Cluster every covered frame; return per-cluster arrays and the set of clustered (frame, object)."""
    k = ds["k"]
    keep = (np.isfinite(ds["x"]) & np.isfinite(ds["y"]) & np.isfinite(ds["vr"])
            & (np.abs(ds["vr"]) > MOVING_MPS) & ds["covered"][k])
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(k[rows], kind="stable")]
    bounds = np.searchsorted(k[rows], np.arange(k.max() + 2))

    C = defaultdict(list)
    clustered = set()
    for f in np.flatnonzero(ds["covered"]):
        r = rows[bounds[f]:bounds[f + 1]]
        if len(r) == 0:
            continue
        x, y, obj = ds["x"][r], ds["y"][r], ds["obj"][r]
        D = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        labels = ca.dbscan(D, D <= EPS_M, MIN_PTS)
        obj_points = defaultdict(int)  # points each object has in this frame after the motion filter
        for o in obj[obj >= 0].tolist():
            obj_points[o] += 1
        for c in range(labels.max() + 1):
            m = labels == c
            o = obj[m]
            real = o[o >= 0]
            if len(real):
                vals, counts = np.unique(real, return_counts=True)
                best = int(vals[counts.argmax()])
                pure = bool((o == best).all())
                cls = int(ds["cls"][r[m][o == best][0]])
                clustered.update(f * BIG + int(v) for v in vals)
            else:
                best, pure, cls = -1, False, -1
            C["k"].append(f)
            C["t"].append(ds["ts"][r[m]].mean())
            C["x"].append(x[m].mean())
            C["y"].append(y[m].mean())
            C["vr"].append(np.median(ds["vr"][r[m]]))
            C["obj"].append(best)
            C["cls"].append(cls)
            C["pure"].append(pure)
            C["whole"].append(pure and obj_points[best] == int(m.sum()))
    C = {key: np.asarray(v) for key, v in C.items()}
    C["ft"] = (C["k"] + 0.5) * W_S
    C["ego"] = ds["ego"][C["k"]]
    return C, clustered


def reference(ds):
    """Per (object, frame): quadratic fit of the object's all-points centroid over +-HALF frames.

    Uses every labelled point of the object, not only those that pass the motion filter, so it
    does not depend on what the pipeline keeps.
    """
    k, obj = ds["k"], ds["obj"]
    mv = (obj >= 0) & ds["covered"][k] & np.isfinite(ds["x"]) & np.isfinite(ds["y"])
    u, inv = np.unique(obj[mv] * BIG + k[mv], return_inverse=True)
    cnt = np.bincount(inv)
    px = np.bincount(inv, ds["x"][mv]) / cnt
    py = np.bincount(inv, ds["y"][mv]) / cnt
    pt = np.bincount(inv, ds["ts"][mv]) / cnt
    uo, uk = u // BIG, u % BIG
    ucls = np.zeros(len(u), np.int64)
    ucls[inv] = ds["cls"][mv]

    def fit(s, i, w):
        tau = pt[s[w]] - pt[s[i]]
        A = np.stack([np.ones_like(tau), tau, 0.5 * tau * tau], 1)
        coef, *_ = np.linalg.lstsq(A, np.stack([px[s[w]], py[s[w]]], 1), rcond=None)
        return coef  # rows: position, velocity, acceleration at the centre frame

    ref, present, pcls = {}, {}, {}
    for o in np.unique(uo):
        s = np.flatnonzero(uo == o)
        kk = uk[s]
        present[int(o)] = kk.tolist()
        pcls[int(o)] = int(ucls[s[0]])
        for i in range(len(s)):
            # need enough frames on both sides for the fit to describe this frame
            w = np.abs(kk - kk[i]) <= HALF
            if w.sum() < 9 or (kk[w] < kk[i]).sum() < 3 or (kk[w] > kk[i]).sum() < 3:
                continue
            coef = fit(s, i, w)
            acc_long = np.nan
            wl = np.abs(kk - kk[i]) <= HALF_LONG
            if wl.sum() >= 17 and (kk[wl] < kk[i]).sum() >= 6 and (kk[wl] > kk[i]).sum() >= 6:
                acc_long = np.linalg.norm(fit(s, i, wl)[2])
            ref[int(u[s[i]])] = (pt[s[i]], coef, int(ucls[s[i]]), acc_long)
    return ref, present, pcls


def chains(C, R1):
    """Part 1: a simple track from every cluster, followed NLOOK frames.

    Each track takes the nearest cluster in its gate in each later frame. Before it has a velocity
    the gate is VMAX * elapsed + MARGIN around its last position; after, R1 around a
    constant-velocity prediction. Velocity is the two-point velocity of its first hit, then an
    even blend of the old estimate and each new two-point velocity.
    """
    order = np.argsort(C["k"], kind="stable")
    k = C["k"][order]
    kmin, kmax = k.min(), k.max()
    starts = np.searchsorted(k, np.arange(kmin, kmax + 2))

    def in_frame(f):
        return order[starts[f - kmin]:starts[f - kmin + 1]] if kmin <= f <= kmax else order[:0]

    n = len(order)
    hits = np.zeros((n, NLOOK), bool)
    switched = np.zeros(n, bool)   # took a cluster whose main object differs from the start's
    speed = np.full(n, np.nan)
    dres_sum, dres_n = np.zeros(n), np.zeros(n)
    valid = np.zeros(n, bool)      # started early enough to be followed all NLOOK frames
    P = np.stack([C["x"], C["y"]], 1)
    for f in range(kmin, kmax - NLOOK + 2):
        b = in_frame(f)
        if len(b) == 0:
            continue
        valid[b] = True
        hits[b, 0] = True
        p, tl = P[b].copy(), C["t"][b].copy()
        v = np.zeros_like(p)
        has_v = np.zeros(len(b), bool)
        for j in range(1, NLOOK):
            cc = in_frame(f + j)
            if len(cc) == 0:
                continue
            dt = C["t"][cc][None, :] - tl[:, None]
            pred = p[:, None, :] + v[:, None, :] * dt[..., None]
            d = np.linalg.norm(pred - P[cc][None], axis=2)
            gate = np.where(has_v[:, None], R1, VMAX * dt + MARGIN)
            d = np.where(d <= gate, d, np.inf)
            nearest = d.argmin(1)
            hit = np.isfinite(d[np.arange(len(b)), nearest])
            if not hit.any():
                continue
            hb, m = np.flatnonzero(hit), cc[nearest[hit]]
            vel = (P[m] - p[hb]) / (C["t"][m] - tl[hb])[:, None]
            v[hb] = np.where(has_v[hb, None], 0.5 * v[hb] + 0.5 * vel, vel)
            has_v[hb] = True
            p[hb], tl[hb] = P[m], C["t"][m]
            hits[b[hb], j] = True
            switched[b[hb]] |= C["obj"][m] != C["obj"][b[hb]]
            # Doppler the track's velocity predicts vs the cluster's measured one
            los = P[m] - C["ego"][m]
            los /= np.linalg.norm(los, axis=1, keepdims=True)
            dres_sum[b[hb]] += np.abs((v[hb] * los).sum(1) - C["vr"][m])
            dres_n[b[hb]] += 1
        speed[b[has_v]] = np.linalg.norm(v[has_v], axis=1)
    dres = np.where(dres_n > 0, dres_sum / np.maximum(dres_n, 1), np.nan)
    return dict(hits=hits[valid], switched=switched[valid], speed=speed[valid], dres=dres[valid],
                real=(C["obj"] >= 0)[valid])


def process_sequence(seq_dir):
    ds = load(seq_dir)
    C, clustered = build_clusters(ds)
    ref, present, pcls = reference(ds)
    out = defaultdict(list)
    out["frames"].append(len(np.unique(C["k"])))
    out["false_starts"].append(int((C["obj"] < 0).sum()))
    out["real_starts"].append(int((C["obj"] >= 0).sum()))

    # 3. measurement noise and 5. cluster time offset, on single-object clusters
    for g in np.flatnonzero(C["pure"]):
        r = ref.get(int(C["obj"][g]) * BIG + int(C["k"][g]))
        if r is None:
            continue
        tc, coef, cl, _ = r
        tau = C["t"][g] - tc
        pref = coef[0] + coef[1] * tau + 0.5 * coef[2] * tau * tau
        vref = coef[1] + coef[2] * tau
        los = np.array([C["x"][g], C["y"][g]]) - C["ego"][g]
        rng = np.linalg.norm(los)
        u = los / rng
        perp = np.array([-u[1], u[0]])
        res = np.array([C["x"][g], C["y"][g]]) - pref
        out[f"res_rad_{cl}"].append(res @ u)
        out[f"res_tan_{cl}"].append(res @ perp)
        out[f"res_rng_{cl}"].append(rng)
        out[f"res_whole_{cl}"].append(C["whole"][g])
        out[f"dop_{cl}"].append(C["vr"][g] - vref @ u)
        out[f"dop_flip_{cl}"].append(C["vr"][g] + vref @ u)
        toff = C["t"][g] - C["ft"][g]
        out["toff"].append(toff)
        out["toff_m"].append(np.linalg.norm(vref) * abs(toff))

    # 4. kinematics
    for tc, coef, cl, acc_long in ref.values():
        out[f"speed_{cl}"].append(np.linalg.norm(coef[1]))
        out[f"acc_{cl}"].append(np.linalg.norm(coef[2]))
        out[f"acc_long_{cl}"].append(acc_long)

    # 2. gaps between clustered frames, and how often each object is clustered at all
    for o, frames in present.items():
        hit_frames = sorted(f for f in frames if f * BIG + o in clustered)
        cl = pcls[o]
        out[f"life_{cl}"].append(len(frames))
        out[f"clustered_{cl}"].append(len(hit_frames))
        if len(hit_frames) >= 2:
            out[f"gap_{cl}"].extend((np.diff(hit_frames) - 1).tolist())

    # 1. simple tracks
    for R1 in R1S:
        for key, v in chains(C, R1).items():
            out[f"ch{R1}_{key}"].append(v)
    return seq_dir.name, out


def pct(a, qs=(50, 90, 95, 99), fmt="{:.2f}"):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "n/a"
    return "  ".join(f"p{q}=" + fmt.format(np.percentile(a, q)) for q in qs)


def robust_sigma(a):
    """Standard deviation estimated from the median absolute deviation, so outliers don't dominate."""
    a = np.asarray(a, float)
    if len(a) == 0:
        return float("nan")
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def main():
    seqs = ca.sequence_dirs(sys.argv[1:])
    A = defaultdict(list)
    with Pool() as pool:
        for i, (name, out) in enumerate(pool.imap_unordered(process_sequence, seqs), 1):
            print(f"[{i}/{len(seqs)}] {name}", file=sys.stderr, flush=True)
            for key, v in out.items():
                A[key].extend(v)

    def cat(key):
        v = A[key]
        return np.concatenate(v) if v and isinstance(v[0], np.ndarray) else np.asarray(v)

    nframes = sum(A["frames"])
    print(f"sequences={len(seqs)}  frames with clusters={nframes}  "
          f"(motion filter {MOVING_MPS} m/s, eps {EPS_M} m, min_pts {MIN_PTS})")
    print(f"clusters per frame: false (static-only)={sum(A['false_starts']) / nframes:.2f}  "
          f"real={sum(A['real_starts']) / nframes:.2f}")

    print(f"\n== 1. Confirmation: simple tracks started from every cluster, followed {NLOOK} frames ==")
    print(f"gate before velocity exists: {VMAX:g} m/s x elapsed + {MARGIN:g} m; after: R1 around the prediction")
    for R1 in R1S:
        hits, real, switched = cat(f"ch{R1}_hits"), cat(f"ch{R1}_real"), cat(f"ch{R1}_switched")
        print(f"\n-- R1 = {R1:g} m --  starts: real={real.sum()} false={(~real).sum()}")
        print(f"   mean frames hit out of {NLOOK}: real={hits[real].sum(1).mean():.2f} "
              f"false={hits[~real].sum(1).mean():.2f}")
        print("   M-of-N  | P(confirm | real start)  P(confirm | false start)  false confirmations/frame  "
              "real: frames to confirm p50/p90")
        for N in (3, 4, 5, 6, 8):
            for M in range(2, N + 1):
                if N == 8 and M not in (4, 5, 6):
                    continue
                ok = hits[:, :N].sum(1) >= M
                when = np.argmax(np.cumsum(hits[:, :N], 1) >= M, 1)[ok & real]
                print(f"   {M}-of-{N}  | {ok[real].mean():22.1%}  {ok[~real].mean():24.1%}  "
                      f"{(ok & ~real).sum() / nframes:25.2f}  "
                      f"{np.percentile(when, 50):.0f}/{np.percentile(when, 90):.0f}")
        ok = hits[:, :5].sum(1) >= 3
        print(f"   3-of-5 confirmed real tracks that stayed on the same object: {(~switched[ok & real]).mean():.1%}")

    hits, real = cat("ch2.0_hits"), cat("ch2.0_real")
    speed, dres = cat("ch2.0_speed"), cat("ch2.0_dres")
    ok = hits[:, :5].sum(1) >= 3
    print("\n-- what separates confirmed false tracks from real ones (R1 = 2 m, 3-of-5) --")
    for name, s in (("real", ok & real), ("false", ok & ~real)):
        print(f"   {name:5}: speed over ground {pct(speed[s], (10, 50, 90))} m/s   "
              f"speed < 1 m/s: {(speed[s] < 1).mean():.1%}   "
              f"|v.u - vr_comp| {pct(dres[s], (50, 90))} m/s")

    print("\n== 2. Real objects: frames between clustered frames (0 = seen in consecutive frames) ==")
    for c, name in enumerate(CLASS_NAMES):
        g = cat(f"gap_{c}")
        if len(g) == 0:
            continue
        life, clus = cat(f"life_{c}"), cat(f"clustered_{c}")
        print(f"  {name:12} gaps: {pct(g, (90, 95, 99, 99.9), '{:.0f}')}  max={g.max()}  "
              f"share of gaps >= 3: {(g >= 3).mean():.2%}")
        print(f"  {'':12} objects={len(life)}  frames present: {pct(life, (10, 50, 90), '{:.0f}')}  "
              f"clustered in < 3 frames: {(clus < 3).mean():.1%}  never clustered: {(clus == 0).mean():.1%}")

    print("\n== 3. Measurement noise: cluster vs reference trajectory (single-object clusters) ==")
    print("   radial = along the line of sight from the ego, tangential = across it; sigma = 1.4826 x MAD")
    for c, name in enumerate(CLASS_NAMES):
        rr = cat(f"res_rad_{c}")
        if len(rr) == 0:
            continue
        tt, rg = cat(f"res_tan_{c}"), cat(f"res_rng_{c}")
        wh = cat(f"res_whole_{c}").astype(bool)
        print(f"  {name:12} n={len(rr):7d}  radial sigma={robust_sigma(rr):.2f} m  "
              f"tangential sigma={robust_sigma(tt):.2f} m  |r| {pct(np.hypot(rr, tt), (50, 90, 99))} m")
        print(f"  {'':12} whole-object clusters: radial sigma={robust_sigma(rr[wh]):.2f} "
              f"tangential sigma={robust_sigma(tt[wh]):.2f}  fragments (n={(~wh).sum()}): "
              f"radial sigma={robust_sigma(rr[~wh]):.2f} tangential sigma={robust_sigma(tt[~wh]):.2f}")
        for lo, hi in ((0, 20), (20, 40), (40, 80), (80, 300)):
            s = (rg >= lo) & (rg < hi)
            if s.sum() > 100:
                print(f"  {'':12}   range {lo:3d}-{hi:3d} m: n={s.sum():6d} radial sigma={robust_sigma(rr[s]):.2f} "
                      f"tangential sigma={robust_sigma(tt[s]):.2f}")
    print("\n   Doppler: cluster median vr_comp vs reference velocity projected on the line of sight")
    for c, name in enumerate(CLASS_NAMES):
        d, d_flip = cat(f"dop_{c}"), cat(f"dop_flip_{c}")
        if len(d) == 0:
            continue
        print(f"  {name:12} vr_comp - v.u: median={np.median(d):+.3f} sigma={robust_sigma(d):.3f} m/s "
              f"|.| {pct(np.abs(d), (50, 90, 99))}   (opposite sign: sigma={robust_sigma(d_flip):.3f})")

    print("\n== 4. Process noise: reference trajectory speed and acceleration ==")
    for c, name in enumerate(CLASS_NAMES):
        s, a = cat(f"speed_{c}"), cat(f"acc_{c}")
        if len(s) == 0:
            continue
        print(f"  {name:12} n={len(s):7d}  speed {pct(s, (50, 90, 99), '{:.1f}')} max={s.max():.1f} m/s")
        print(f"  {'':12} |accel| 1 s fit: {pct(a, (50, 90, 95, 99), '{:.2f}')} m/s^2   "
              f"2 s fit: {pct(cat(f'acc_long_{c}'), (50, 90, 95, 99), '{:.2f}')} m/s^2")

    print("\n== 5. Cluster time vs frame time ==")
    to, tm = cat("toff"), cat("toff_m")
    print(f"  cluster t_s - frame_time: {pct(to * 1000, (1, 50, 99), '{:.1f}')} ms   "
          f"|offset| {pct(np.abs(to) * 1000, (50, 90, 99), '{:.1f}')} ms")
    print(f"  object distance travelled over that offset: {pct(tm, (50, 90, 99))} m")


if __name__ == "__main__":
    main()
