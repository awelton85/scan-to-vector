"""Scan -> clean LINE/ARC geometry (classical, no AI).

Pipeline:
  1. ink mask: dark pixels (threshold), small specks removed
  2. stroke-width filter: keep strokes at least --min-width px thick (drops paver
     hatching and thin leaders; object lines are usually the heavier pens)
  3. skeleton -> paths between junctions (skan)
  4. each path split into straight runs (RDP) and curved runs
  5. straight runs: least-squares centerline through ALL ink pixels of the stroke
     (both edges), so the line sits on the true stroke center to sub-pixel
  6. collinear pieces merged across gaps (text crossings, breaks)
  7. corners: nearby line ends extended to their exact intersection
  8. curved runs: best-fit circle -> ARC if the fit is good
Output: DXF (LINE/ARC) in inches at the scan's dpi (scale 1:1 to the PAPER; you
set real scale in Fusion/AutoCAD), plus an overlay PNG for checking.
Usage: python trace_lines.py scan.png [--dpi 300] [--min-width 3] [--out name]
"""
import argparse, math, json
import numpy as np
import cv2
from skimage.morphology import skeletonize, remove_small_objects
from skan import Skeleton

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--dpi", type=float, default=300)
ap.add_argument("--thresh", type=int, default=110, help="ink = gray below this")
ap.add_argument("--min-width", type=float, default=3.0, help="min stroke width in px to keep")
ap.add_argument("--min-len", type=float, default=25, help="min line length in px")
ap.add_argument("--out", default=None)
ap.add_argument("--max-rms", type=float, default=1.6, help="max wobble (px) for a stroke to count as a printed straight line")
ap.add_argument("--text-max", type=float, default=0.22, help="components smaller than this (paper inches) are treated as text and dropped")
a = ap.parse_args()
TEXT_MAX = a.text_max * a.dpi
import os
DEBUG = bool(os.environ.get("TRACE_DEBUG"))
out = a.out or a.image.rsplit(".", 1)[0] + "_trace"

g = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE).astype(np.float32)
H, W = g.shape
ink = g < a.thresh
ink = remove_small_objects(ink, max_size=30)
# drop small isolated components (lettering, arrowheads, specks): bbox under --text-max
n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), 8)
small = np.zeros(n_cc, bool)
small[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) < TEXT_MAX
ink &= ~small[lab]

# stroke-width filter via distance transform on the skeleton
dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
sk = skeletonize(ink)
keep_sk = sk & (dist * 2 >= a.min_width)
# rebuild a "thick-stroke" mask: pixels within the local radius of kept skeleton points
ys, xs = np.nonzero(keep_sk)
thick = np.zeros_like(ink, dtype=np.uint8)
for y, x in zip(ys, xs):
    cv2.circle(thick, (int(x), int(y)), int(math.ceil(dist[y, x])) + 1, 1, -1)
thick = (thick > 0) & ink
sk2 = skeletonize(remove_small_objects(thick, max_size=40))
weight = np.clip((a.thresh - g) / a.thresh, 0, 1) * thick   # darker = more weight

# ---------- paths ----------
S = Skeleton(sk2)
paths = [S.path_coordinates(i)[:, ::-1].astype(float) for i in range(S.n_paths)]  # (x,y)


def rdp(pts, eps):
    if len(pts) < 3:
        return [0, len(pts) - 1]
    a_, b_ = pts[0], pts[-1]
    d = b_ - a_
    n = np.hypot(*d) or 1e-9
    rel_ = pts - a_
    dist_ = np.abs(d[0] * rel_[:, 1] - d[1] * rel_[:, 0]) / n
    i = int(np.argmax(dist_))
    if dist_[i] > eps:
        l = rdp(pts[: i + 1], eps); r = rdp(pts[i:], eps)
        return l[:-1] + [x + i for x in r]
    return [0, len(pts) - 1]


def fit_line(p0, p1, half_band):
    """Weighted PCA line through ink pixels within half_band of segment p0-p1."""
    x0, y0 = np.floor(np.minimum(p0, p1) - half_band - 1).astype(int)
    x1, y1 = np.ceil(np.maximum(p0, p1) + half_band + 1).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W - 1), min(y1, H - 1)
    sub = weight[y0:y1 + 1, x0:x1 + 1]
    yy, xx = np.nonzero(sub > 0)
    if len(xx) < 8:
        return None
    P = np.stack([xx + x0, yy + y0], 1).astype(float)
    d = p1 - p0; L = np.hypot(*d); u = d / L; nrm = np.array([-u[1], u[0]])
    rel = P - p0
    t = rel @ u; off = rel @ nrm
    m = (np.abs(off) <= half_band) & (t >= -1) & (t <= L + 1)
    if m.sum() < 8:
        return None
    w = sub[yy[m], xx[m]]
    Q = P[m]; c = (Q * w[:, None]).sum(0) / w.sum()
    C = ((Q - c).T * w) @ (Q - c) / w.sum()
    ev, evec = np.linalg.eigh(C)
    dirn = evec[:, 1]
    tt = (Q - c) @ dirn
    return {"c": c, "u": dirn / np.hypot(*dirn), "t0": tt.min(), "t1": tt.max(),
            "rms": float(np.sqrt(ev[0])), "n": int(m.sum())}


def fit_circle(P):
    x, y = P[:, 0], P[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1); b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2; r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0))
    res = np.abs(np.hypot(x - cx, y - cy) - r)
    return cx, cy, r, float(np.sqrt((res ** 2).mean()))


lines, arcs = [], []
BAND = max(3.0, a.min_width * 1.5)


def path_line_rms(P):
    c = P.mean(0); C = np.cov((P - c).T)
    ev = np.linalg.eigvalsh(C)
    return math.sqrt(max(ev[0], 0))


def handle(P, depth=0):
    """Fit a skeleton run as one line, one arc, or split at its worst point and recurse."""
    if len(P) < 8:
        return
    span = np.hypot(*(P[-1] - P[0]))
    lrms = path_line_rms(P)
    if lrms < 0.9 and span >= a.min_len:
        f = fit_line(P[0], P[-1], BAND)
        if f and f["rms"] < a.max_rms:
            lines.append(f)
        return
    if len(P) >= 20:
        cx, cy, r, crms = fit_circle(P)
        ang = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
        sweep = abs(ang[-1] - ang[0])
        mono = np.all(np.diff(ang) >= -1e-3) or np.all(np.diff(ang) <= 1e-3)
        if crms < 0.9 and mono and sweep > math.radians(8) and r < 20 * max(W, H):
            # refine on ink pixels near the circle
            x0, y0 = int(max(P[:, 0].min() - BAND, 0)), int(max(P[:, 1].min() - BAND, 0))
            x1, y1 = int(min(P[:, 0].max() + BAND, W - 1)), int(min(P[:, 1].max() + BAND, H - 1))
            sub = weight[y0:y1 + 1, x0:x1 + 1]; yy, xx = np.nonzero(sub > 0)
            Q = np.stack([xx + x0, yy + y0], 1).astype(float)
            m = np.abs(np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - r) <= BAND
            if m.sum() > 20:
                cx, cy, r, _ = fit_circle(Q[m])
            arcs.append({"cx": cx, "cy": cy, "r": r, "a0": float(ang[0]), "a1": float(ang[-1]), "rms": crms, "P": P})
            return
    if depth > 12:
        return
    # split at the point farthest from the chord
    d = P[-1] - P[0]; n = np.hypot(*d) or 1e-9
    rel = P - P[0]
    dd = np.abs(d[0] * rel[:, 1] - d[1] * rel[:, 0]) / n
    if n < 1e-6 or dd.max() < 1e-6:
        k = len(P) // 2
    else:
        k = int(np.argmax(dd))
    k = min(max(k, 4), len(P) - 5)
    handle(P[: k + 1], depth + 1); handle(P[k:], depth + 1)


for pts in paths:
    handle(pts)

# ---------- merge co-circular arcs (and absorb short lines lying on them) ----------
def arc_span(P, cx, cy):
    """Smallest angular interval covering all points; returns (a0, a1) with a1 > a0."""
    ang = np.sort(np.mod(np.arctan2(P[:, 1] - cy, P[:, 0] - cx), 2 * np.pi))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    k = int(np.argmax(gaps))
    if gaps[k] < math.radians(5):            # full circle
        return 0.0, 2 * np.pi
    a0 = ang[(k + 1) % len(ang)]; a1 = ang[k]
    if a1 < a0: a1 += 2 * np.pi
    return float(a0), float(a1)


def max_inner_gap(P, cx, cy):
    """Largest angular gap INSIDE the arc's covered span (0 if points are continuous)."""
    ang = np.sort(np.mod(np.arctan2(P[:, 1] - cy, P[:, 0] - cx), 2 * np.pi))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    if len(gaps) < 2:
        return 0.0
    return float(np.sort(gaps)[-2])


for _round in range(6):   # merge arcs, absorb lines, repeat (absorbed lines bridge arc pieces)
    changed = True
    while changed:
        changed = False
        for i in range(len(arcs)):
            for j in range(i + 1, len(arcs)):
                A_, B_ = arcs[i], arcs[j]
                if abs(A_["r"] - B_["r"]) > 0.2 * max(A_["r"], B_["r"]) or \
                   math.hypot(A_["cx"] - B_["cx"], A_["cy"] - B_["cy"]) > 0.2 * max(A_["r"], B_["r"]):
                    continue
                # must touch: closest points of the two pieces within a few stroke widths
                dmin = np.min(np.hypot(*(A_["P"][::4, None, :] - B_["P"][None, ::4, :]).transpose(2, 0, 1)))
                P = np.vstack([A_["P"], B_["P"]])
                cx, cy, r, rms = fit_circle(P)
                gap = max_inner_gap(P, cx, cy)
                # pieces must be continuous along the circle: touching, or angular gap tiny
                if rms > 1.2 or gap > math.radians(12) or (dmin > 4 * BAND and gap > math.radians(3)):
                    continue
                a0, a1 = arc_span(P, cx, cy)
                arcs[i] = {"cx": cx, "cy": cy, "r": r, "a0": a0, "a1": a1, "rms": rms, "P": P}
                arcs.pop(j); changed = True
                break
            if changed:
                break
    # absorb short straight pieces that lie on an arc AND touch it (contiguous)
    for c in arcs:
        if abs(c["a1"] - c["a0"]) < math.radians(20):
            continue
        keep = []
        for f in lines:
            p0 = f["c"] + f["u"] * f["t0"]; p1 = f["c"] + f["u"] * f["t1"]
            pm = (p0 + p1) / 2
            chord = np.hypot(*(p1 - p0)); sag = chord * chord / (8 * c["r"])
            dev = lambda q: abs(math.hypot(q[0] - c["cx"], q[1] - c["cy"]) - c["r"])
            on = dev(p0) < sag + 2.5 and dev(p1) < sag + 2.5 and dev(pm) < sag + 2.5
            near = min(np.min(np.hypot(c["P"][:, 0] - q[0], c["P"][:, 1] - q[1])) for q in (p0, p1)) < 6 * BAND
            if on and near and np.hypot(*(p1 - p0)) < 0.5 * c["r"]:
                seg = np.linspace(p0, p1, 20); v = seg - [c["cx"], c["cy"]]
                seg = np.array([c["cx"], c["cy"]]) + v / np.hypot(v[:, 0], v[:, 1])[:, None] * c["r"]
                P2 = np.vstack([c["P"], seg])
                if max_inner_gap(P2, c["cx"], c["cy"]) <= math.radians(12):
                    c["P"] = P2
                    continue
            keep.append(f)
        lines[:] = keep
        c["cx"], c["cy"], c["r"], c["rms"] = fit_circle(c["P"])
        c["a0"], c["a1"] = arc_span(c["P"], c["cx"], c["cy"])
# drop tiny arcs (handwriting curls, arrowheads): arc length under --min-len px
arcs[:] = [c for c in arcs if c["r"] * min(abs(c["a1"] - c["a0"]), 2 * math.pi) >= 2 * a.min_len]
# an "arc" that is nearly straight is really a line: drop it (its pixels were short pieces)
arcs[:] = [c for c in arcs if c["r"] * (1 - math.cos(min(abs(c["a1"] - c["a0"]), math.pi) / 2)) >= 2.0]

# ---------- merge collinear ----------
def endpoints(f):
    return f["c"] + f["u"] * f["t0"], f["c"] + f["u"] * f["t1"]

merged = True
while merged:
    merged = False
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            A_, B_ = lines[i], lines[j]
            cosang = abs(A_["u"] @ B_["u"])
            if cosang < math.cos(math.radians(0.8)):
                continue
            nrm = np.array([-A_["u"][1], A_["u"][0]])
            if abs((B_["c"] - A_["c"]) @ nrm) > 1.5:
                continue
            # gap along the line
            tb = [(e - A_["c"]) @ A_["u"] for e in endpoints(B_)]
            lo, hi = min(tb), max(tb)
            gap = max(lo - A_["t1"], A_["t0"] - hi, 0)
            if gap > 60:
                continue
            # combine weighted by pixel count
            n = A_["n"] + B_["n"]
            u = A_["u"] if A_["u"] @ B_["u"] > 0 else -A_["u"]
            u = (A_["u"] * A_["n"] + (B_["u"] if B_["u"] @ u > 0 else -B_["u"]) * B_["n"]) / n
            u /= np.hypot(*u)
            c = (A_["c"] * A_["n"] + B_["c"] * B_["n"]) / n
            ts = [(e - c) @ u for e in (*endpoints(A_), *endpoints(B_))]
            lines[i] = {"c": c, "u": u, "t0": min(ts), "t1": max(ts), "rms": max(A_["rms"], B_["rms"]), "n": n}
            lines.pop(j); merged = True
            break
        if merged:
            break

# ---------- corners: extend nearby ends to the intersection ----------
SNAP = max(12.0, a.min_width * 4)
ends = []
for k, f in enumerate(lines):
    p0, p1 = endpoints(f); ends += [(k, 0, p0), (k, 1, p1)]
corners = 0
for ia in range(len(ends)):
    for ib in range(ia + 1, len(ends)):
        ka, sa, pa = ends[ia]; kb, sb, pb = ends[ib]
        if ka == kb or np.hypot(*(pa - pb)) > SNAP:
            continue
        A_, B_ = lines[ka], lines[kb]
        cross = A_["u"][0] * B_["u"][1] - A_["u"][1] * B_["u"][0]
        if abs(cross) < math.sin(math.radians(8)):
            continue
        d = B_["c"] - A_["c"]
        ta = (d[0] * B_["u"][1] - d[1] * B_["u"][0]) / cross
        X = A_["c"] + A_["u"] * ta
        if np.hypot(*(X - pa)) > SNAP * 1.5 or np.hypot(*(X - pb)) > SNAP * 1.5:
            continue
        for f, s in ((A_, sa), (B_, sb)):
            t = (X - f["c"]) @ f["u"]
            if s == 0: f["t0"] = t
            else: f["t1"] = t
        corners += 1

# line-to-arc corners: move a line end onto the circle and stretch the arc to meet it
for f in lines:
    for side in (0, 1):
        pe = f["c"] + f["u"] * (f["t0"] if side == 0 else f["t1"])
        for c in arcs:
            ends_ = [np.array([c["cx"] + c["r"] * math.cos(t_), c["cy"] + c["r"] * math.sin(t_)]) for t_ in (c["a0"], c["a1"])]
            if abs(c["a1"] - c["a0"]) >= 2 * math.pi - 1e-6 or min(np.hypot(*(pe - e_)) for e_ in ends_) > SNAP * 1.5:
                continue   # only join a line to an arc at the arc's own end
            # intersect infinite line with circle
            d = f["c"] - np.array([c["cx"], c["cy"]])
            b = d @ f["u"]; cc = d @ d - c["r"] ** 2; disc = b * b - cc
            if disc < 0:
                continue
            ts = [-b - math.sqrt(disc), -b + math.sqrt(disc)]
            t_now = f["t0"] if side == 0 else f["t1"]
            t = min(ts, key=lambda x: abs(x - t_now))
            if abs(t - t_now) > SNAP * 1.5:
                continue
            X = f["c"] + f["u"] * t
            if side == 0: f["t0"] = t
            else: f["t1"] = t
            c["P"] = np.vstack([c["P"], X[None, :]])
            c["a0"], c["a1"] = arc_span(c["P"], c["cx"], c["cy"])
            corners += 1
            break

# ---------- outputs ----------
import ezdxf
doc = ezdxf.new("R2010", setup=True); doc.units = ezdxf.units.IN
msp = doc.modelspace()
doc.layers.add("TRACE_LINES", color=1); doc.layers.add("TRACE_ARCS", color=3)
toin = lambda p: (p[0] / a.dpi, (H - p[1]) / a.dpi)          # px -> paper inches, y up
for f in lines:
    p0, p1 = endpoints(f)
    if np.hypot(*(p1 - p0)) >= a.min_len:
        msp.add_line(toin(p0), toin(p1), dxfattribs={"layer": "TRACE_LINES"})
for c in arcs:
    a0, a1 = -math.degrees(c["a0"]), -math.degrees(c["a1"])   # y flip reverses angles
    s, e = (a1, a0) if c["a1"] > c["a0"] else (a0, a1)
    msp.add_arc(toin((c["cx"], c["cy"])), c["r"] / a.dpi, s, e, dxfattribs={"layer": "TRACE_ARCS"})
doc.saveas(out + ".dxf")

ov = cv2.cvtColor(np.clip(255 - (255 - g) * 0.35, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
for f in lines:
    p0, p1 = endpoints(f)
    if np.hypot(*(p1 - p0)) >= a.min_len:
        cv2.line(ov, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (0, 0, 230), 2, cv2.LINE_AA)
for c in arcs:
    angs = np.linspace(c["a0"], c["a1"], 80)
    pts_ = np.stack([c["cx"] + c["r"] * np.cos(angs), c["cy"] + c["r"] * np.sin(angs)], 1)
    cv2.polylines(ov, [np.round(pts_).astype(np.int32)], False, (0, 160, 0), 2, cv2.LINE_AA)
cv2.imwrite(out + "_overlay.png", ov)
json.dump({"lines": [{"p0": list(map(float, endpoints(f)[0])), "p1": list(map(float, endpoints(f)[1])), "rms": f["rms"]} for f in lines],
           "arcs": [{k: v for k, v in c.items() if k != "P"} for c in arcs]}, open(out + ".json", "w"))
print(f"{len(lines)} lines, {len(arcs)} arcs, {corners} corners snapped -> {out}.dxf, {out}_overlay.png")
