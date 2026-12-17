"""Measure what clustering has to work with, and sweep DBSCAN settings against the labels.

Frames are the pipeline's: fixed 75 ms bins from the first radar timestamp, kept only when the
whole window has odometry coverage. Each frame is filtered like the pipeline's motion stage
(|vr_compensated| > 0.3 m/s). The dataset's x_seq, y_seq and vr_compensated stand in for the
pipeline's own values, which match them to millimeters (see docs/conventions.md). Labels are
used here only to score settings offline; the pipeline never sees them.

Part 1, data shape (no clustering):
  - points per frame after the motion filter (decides brute-force vs. spatial index)
  - per object per frame: point count, and the largest gap inside the object (the eps needed
    to connect all its points: the longest edge of its minimum spanning tree)
  - closest distance between two different objects in the same frame
  - |delta vr_comp| for nearby point pairs, same object vs. different objects (for the gate)

Part 2, DBSCAN sweep over eps x min_pts x velocity gate. min_pts counts the point itself, as
in standard DBSCAN. Two points are neighbors if they are within eps (inclusive) and, with a
gate, their vr_comp differs by at most the gate.

Usage:
  python cluster_analysis.py                  # all sequences
  python cluster_analysis.py sequence_1 ...   # specific ones
"""

import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RT_DATA_DIR", REPO / "data/RadarScenes/data"))

WINDOW_US = 75_000
MOVING_MPS = 0.3      # motion filter threshold, same as the pipeline
STATIC_LABEL = 11
NEAR_M = 2.5          # "nearby" pairs for the velocity-difference stats

EPS_M = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
MIN_PTS = (1, 2, 3)
GATES_MPS = (None, 1.0, 2.0, 4.0)   # None = no velocity gate

# RadarScenes label_id -> class group
CLASS_NAMES = ("vehicle", "two-wheeler", "pedestrian", "other")
LABEL_TO_CLASS = np.full(12, -1)
LABEL_TO_CLASS[[0, 1, 2, 3, 4]] = 0   # car, large vehicle, truck, bus, train
LABEL_TO_CLASS[[5, 6]] = 1            # bicycle, motorized two-wheeler
LABEL_TO_CLASS[[7, 8]] = 2            # pedestrian, pedestrian group
LABEL_TO_CLASS[[9, 10]] = 3           # animal, other
N_CLASSES = len(CLASS_NAMES)

SETTINGS = [(g, e, m) for g in GATES_MPS for e in EPS_M for m in MIN_PTS]


def sequence_dirs(names):
    """Sequences named on the command line, or every sequence, in numeric order."""
    if names:
        return [DATA / n for n in names]
    dirs = [p for p in DATA.glob("sequence_*") if (p / "radar_data.h5").exists()]
    return sorted(dirs, key=lambda p: int(p.name.split("_")[1]))


def load_frames(seq_dir):
    """Yield (x, y, vr, obj, cls) per processed frame, after the motion filter.

    obj is a per-sequence object index (-1 for static), cls its class group (-1 for static).
    Frames with no kept points are yielded too, so per-frame counts include them.
    """
    with h5py.File(seq_dir / "radar_data.h5", "r") as f:
        d = f["radar_data"]
        t = d["timestamp"][:]
        x, y, vr = d["x_seq"][:], d["y_seq"][:], d["vr_compensated"][:]
        tid, lab = d["track_id"][:], d["label_id"][:]
        t_odo = f["odometry"]["timestamp"][:]

    t0 = t.min()
    k = (t - t0) // WINDOW_US

    # a frame is processed only if its whole window has odometry coverage
    k_all = np.arange(k.max() + 1)
    start = t0 + k_all * WINDOW_US
    covered = (t_odo.min() <= start) & (t_odo.max() >= start + WINDOW_US - 1)

    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(vr)
    keep = finite & (np.abs(vr) > MOVING_MPS) & covered[k]

    _, obj = np.unique(tid, return_inverse=True)
    obj = np.where(lab == STATIC_LABEL, -1, obj)
    cls = LABEL_TO_CLASS[lab]

    k, x, y, vr, obj, cls = k[keep], x[keep], y[keep], vr[keep], obj[keep], cls[keep]
    order = np.argsort(k, kind="stable")
    k, x, y, vr, obj, cls = k[order], x[order], y[order], vr[order], obj[order], cls[order]
    bounds = np.searchsorted(k, k_all, side="left")
    bounds = np.append(bounds, len(k))

    for i in np.flatnonzero(covered):
        s = slice(bounds[i], bounds[i + 1])
        yield (x[s].astype(np.float64), y[s].astype(np.float64), vr[s].astype(np.float64),
               obj[s], cls[s])


def dbscan(D, A, min_pts):
    """Labels per point (-1 = noise) given distances D and neighbor matrix A (self included)."""
    n = len(D)
    core = A.sum(1) >= min_pts
    labels = np.full(n, -1)
    if not core.any():
        return labels
    ci = np.flatnonzero(core)
    _, comp = connected_components(csr_matrix(A[np.ix_(ci, ci)]), directed=False)
    labels[ci] = comp
    # border points join the cluster of their nearest core neighbor
    border = ~core & A[:, core].any(1)
    if border.any():
        bi = np.flatnonzero(border)
        Db = np.where(A[np.ix_(bi, ci)], D[np.ix_(bi, ci)], np.inf)
        labels[bi] = comp[Db.argmin(1)]
    return labels


def score(labels, obj, cls, acc):
    """Add one frame's object- and cluster-level outcomes to acc."""
    n = len(labels)
    mv = obj >= 0

    # object level: per object, how many distinct clusters and whether any point is noise
    if mv.any():
        uo, oi = np.unique(obj[mv], return_inverse=True)
        ocls = np.zeros(len(uo), dtype=int)
        ocls[oi] = cls[mv]
        keys = np.unique(oi * (n + 1) + (labels[mv] + 1))
        ko, kl = keys // (n + 1), keys % (n + 1) - 1
        n_clusters = np.bincount(ko[kl >= 0], minlength=len(uo))
        has_noise = np.bincount(ko[kl < 0], minlength=len(uo)) > 0
        missed = n_clusters == 0
        whole = (n_clusters == 1) & ~has_noise
        split = n_clusters >= 2
        acc["obj_total"] += np.bincount(ocls, minlength=N_CLASSES)
        acc["obj_missed"] += np.bincount(ocls[missed], minlength=N_CLASSES)
        acc["obj_whole"] += np.bincount(ocls[whole], minlength=N_CLASSES)
        acc["obj_split"] += np.bincount(ocls[split], minlength=N_CLASSES)

    # cluster level: per cluster, how many distinct objects and whether it holds static points
    cl = labels >= 0
    if cl.any():
        n_cl = labels.max() + 1
        obj_mapped = np.where(mv, obj, -1)
        keys = np.unique(labels[cl] * (obj_mapped.max() + 2) + (obj_mapped[cl] + 1))
        kc, ko = keys // (obj_mapped.max() + 2), keys % (obj_mapped.max() + 2) - 1
        n_objs = np.bincount(kc[ko >= 0], minlength=n_cl)
        acc["cl_total"] += n_cl
        acc["cl_static_only"] += int((n_objs == 0).sum())
        acc["cl_one_obj"] += int((n_objs == 1).sum())
        acc["cl_merged"] += int((n_objs >= 2).sum())

    st = ~mv
    acc["static_total"] += int(st.sum())
    acc["static_noise"] += int((st & (labels < 0)).sum())
    if st.any() and cl.any():
        obj_clusters = np.unique(labels[mv & cl])
        acc["static_in_obj_cluster"] += int((st & np.isin(labels, obj_clusters)).sum())


def shape_stats(x, y, vr, obj, cls, D, out):
    """Data-shape stats for one frame (part 1)."""
    out["points_per_frame"].append(len(x))
    mv = obj >= 0
    objs = np.unique(obj[mv])
    for o in objs:
        idx = np.flatnonzero(obj == o)
        c = cls[idx[0]]
        out[f"obj_points_{c}"].append(len(idx))
        if len(idx) >= 2:
            mst = minimum_spanning_tree(csr_matrix(D[np.ix_(idx, idx)] + 1e-9))
            out[f"obj_gap_{c}"].append(mst.data.max())
    # closest distance between two different objects in this frame
    if len(objs) >= 2:
        Dm = np.where(mv[:, None] & mv[None, :] & (obj[:, None] != obj[None, :]), D, np.inf)
        out["inter_obj_min_dist"].append(Dm.min())
    # |dvr| for nearby pairs: same object vs. different objects
    iu = np.triu_indices(len(x), 1)
    near = D[iu] <= NEAR_M
    a, b = iu[0][near], iu[1][near]
    both = mv[a] & mv[b]
    dvr = np.abs(vr[a] - vr[b])
    out["dvr_same_obj"].extend(dvr[both & (obj[a] == obj[b])])
    out["dvr_diff_obj"].extend(dvr[both & (obj[a] != obj[b])])
    out["dvr_obj_static"].extend(dvr[mv[a] ^ mv[b]])


def process_sequence(seq_dir):
    acc = {s: defaultdict(lambda: np.zeros(N_CLASSES, dtype=np.int64)) for s in SETTINGS}
    for s in SETTINGS:
        for key in ("cl_total", "cl_static_only", "cl_one_obj", "cl_merged", "static_total",
                    "static_noise", "static_in_obj_cluster"):
            acc[s][key] = 0
    out = defaultdict(list)

    for x, y, vr, obj, cls in load_frames(seq_dir):
        n = len(x)
        if n == 0:
            out["points_per_frame"].append(0)
            continue
        D = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        V = np.abs(vr[:, None] - vr[None, :])
        shape_stats(x, y, vr, obj, cls, D, out)
        for g in GATES_MPS:
            G = np.ones_like(D, dtype=bool) if g is None else V <= g
            for e in EPS_M:
                A = (D <= e) & G
                for m in MIN_PTS:
                    score(dbscan(D, A, m), obj, cls, acc[(g, e, m)])

    acc = {s: dict(v) for s, v in acc.items()}
    return seq_dir.name, acc, {k: np.asarray(v) for k, v in out.items()}


def pct(a, qs=(50, 90, 95, 99)):
    if len(a) == 0:
        return "n/a"
    return "  ".join(f"p{q}={np.percentile(a, q):.2f}" for q in qs)


def main():
    seqs = sequence_dirs(sys.argv[1:])
    total = {s: None for s in SETTINGS}
    shape = defaultdict(list)

    with Pool() as pool:
        for i, (name, acc, out) in enumerate(pool.imap_unordered(process_sequence, seqs), 1):
            print(f"[{i}/{len(seqs)}] {name}", file=sys.stderr)
            for s in SETTINGS:
                if total[s] is None:
                    total[s] = acc[s]
                else:
                    for k, v in acc[s].items():
                        total[s][k] = total[s][k] + v
            for k, v in out.items():
                shape[k].append(v)
    shape = {k: np.concatenate(v) for k, v in shape.items()}

    print(f"Sequences: {len(seqs)}\n")
    print("== Part 1: data shape ==")
    ppf = shape["points_per_frame"]
    print(f"frames: {len(ppf)}, points per frame after motion filter: mean={ppf.mean():.1f}  "
          f"{pct(ppf)}  max={ppf.max()}")
    print(f"pairwise checks per frame (n^2): mean={np.mean(ppf.astype(float) ** 2):.0f}  "
          f"p99={np.percentile(ppf.astype(float) ** 2, 99):.0f}")
    print("\nper object per frame:")
    for c, name in enumerate(CLASS_NAMES):
        pts = shape.get(f"obj_points_{c}", np.array([]))
        gap = shape.get(f"obj_gap_{c}", np.array([]))
        if len(pts) == 0:
            continue
        print(f"  {name:12} n={len(pts):7d}  points: {pct(pts)}  single-point: "
              f"{(pts == 1).mean():.1%}")
        print(f"  {'':12} largest internal gap (m): {pct(gap)}")
    print(f"\nclosest distance between two different objects (m): {pct(shape['inter_obj_min_dist'], (1, 5, 10, 50))}")
    print(f"\n|delta vr_comp| for pairs within {NEAR_M} m (m/s):")
    print(f"  same object:        {pct(shape['dvr_same_obj'])}")
    print(f"  different objects:  {pct(shape['dvr_diff_obj'], (5, 10, 25, 50))}")
    print(f"  object vs static:   {pct(shape['dvr_obj_static'], (5, 10, 25, 50))}")

    print("\n== Part 2: DBSCAN sweep ==")
    print("objects: % of (object, frame) pairs. whole = all points in one cluster; split = in 2+")
    print("clusters; missed = all points noise. clusters: % of clusters. static = leaked static points.\n")
    hdr = (f"{'gate':>5} {'eps':>4} {'minp':>4} | {'veh whole':>9} {'veh split':>9} {'veh miss':>8} "
           f"{'ped whole':>9} {'ped miss':>8} | {'cl merged':>9} {'cl static':>9} | {'st noise':>8} "
           f"{'st in obj':>9}")
    print(hdr)
    print("-" * len(hdr))
    for s in SETTINGS:
        g, e, m = s
        a = total[s]
        ot = a["obj_total"]
        r = lambda key, c: a[key][c] / ot[c] if ot[c] else float("nan")
        ct = a["cl_total"] or 1
        st = a["static_total"] or 1
        gs = "none" if g is None else f"{g:g}"
        print(f"{gs:>5} {e:4.1f} {m:4d} | {r('obj_whole', 0):9.1%} {r('obj_split', 0):9.1%} "
              f"{r('obj_missed', 0):8.1%} {r('obj_whole', 2):9.1%} {r('obj_missed', 2):8.1%} | "
              f"{a['cl_merged'] / ct:9.1%} {a['cl_static_only'] / ct:9.1%} | "
              f"{a['static_noise'] / st:8.1%} {a['static_in_obj_cluster'] / st:9.1%}")

    print("\ntwo-wheeler / other, whole and missed, for the same rows:")
    for s in SETTINGS:
        g, e, m = s
        a = total[s]
        ot = a["obj_total"]
        gs = "none" if g is None else f"{g:g}"
        parts = []
        for c in (1, 3):
            parts.append(f"{CLASS_NAMES[c]} whole={a['obj_whole'][c] / ot[c]:.1%} "
                         f"miss={a['obj_missed'][c] / ot[c]:.1%}" if ot[c] else f"{CLASS_NAMES[c]} n/a")
        print(f"{gs:>5} {e:4.1f} {m:4d} | " + " | ".join(parts))
    print(f"\nobject-frames per class: " + ", ".join(
        f"{CLASS_NAMES[c]}={total[SETTINGS[0]]['obj_total'][c]}" for c in range(N_CLASSES)))
    print(f"leaked static points: {total[SETTINGS[0]]['static_total']}")


if __name__ == "__main__":
    main()
