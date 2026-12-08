"""Measure an Unlimited-SVG output against the synthetic test's known geometry.

Two directions, both in inches at the test's scale:
  precision: every SVG line point -> nearest true line (is what it drew real?)
  recall:    every true line point -> nearest SVG point (did it miss anything?)
Also: which dimension/label texts came back as real text.
Usage: python eval_svg.py out\\test_scan.svg test_truth.json
"""
import json, sys
import numpy as np
from svgelements import SVG, Shape, Path as SPath, Text

svg_path, truth_path = sys.argv[1], sys.argv[2]
T = json.load(open(truth_path, encoding="utf-8"))
ppi = T["ppi"]

def densify(pts, step=1.0):
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.hypot(x1 - x0, y1 - y0) / step))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(np.hstack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]))
    out.append(np.array([pts[-1]]))
    return np.vstack(out)

truth = {k: densify(v) for k, v in T["polylines"].items()}
truth_all = np.vstack(list(truth.values()))

svg = SVG.parse(svg_path, reify=True)
W, H = T["size"]
samples, texts, n_shapes = [], [], 0
for e in svg.elements():
    if isinstance(e, Text):
        if e.text:
            texts.append(e.text.strip())
        continue
    if not isinstance(e, Shape):
        continue
    p = SPath(e)
    if len(p) == 0:
        continue
    L = p.length(error=1e-3)
    if not L or L < 1:
        continue
    pts = np.asarray(p.npoint(np.linspace(0, 1, max(2, int(L)))), dtype=float).reshape(-1, 2)
    # ignore a full-canvas background rectangle
    xs, ys = pts[:, 0], pts[:, 1]
    if (xs.max() - xs.min()) > 0.97 * W and (ys.max() - ys.min()) > 0.97 * H:
        continue
    samples.append(pts); n_shapes += 1
if not samples:
    sys.exit("No drawable geometry found in the SVG.")
S = np.vstack(samples)

def nearest(a, b, chunk=4000):
    out = np.empty(len(a))
    for i in range(0, len(a), chunk):
        d = ((a[i:i + chunk, None, :] - b[None, :, :]) ** 2).sum(-1)
        out[i:i + chunk] = np.sqrt(d.min(1))
    return out

prec = nearest(S, truth_all) / ppi
def stats(d):
    return f"median {np.median(d):.3f}\"  95% {np.percentile(d, 95):.3f}\"  max {d.max():.3f}\""

print(f"SVG: {n_shapes} shapes, {len(S)} sample points, {len(texts)} text elements")
print(f"precision (SVG -> truth): {stats(prec)}")
print(f"  share of SVG points within 1/16\": {100 * np.mean(prec <= 1 / 16):.1f}%   within 1/4\": {100 * np.mean(prec <= 0.25):.1f}%")
print("recall (truth -> SVG), per line:")
for k, v in truth.items():
    r = nearest(v, S) / ppi
    tag = " (object)" if k in T["object_lines"] else ""
    print(f"  {k:14s}{tag:10s} {stats(r)}   covered within 1/16\": {100 * np.mean(r <= 1 / 16):5.1f}%")
norm = lambda s: s.replace("”", '"').replace("″", '"').replace(" ", "").upper()
found = {norm(t) for t in texts}
print("texts:", ", ".join(f"{t} {'OK' if norm(t) in found else 'missing'}" for t in T["texts"]))
extra = [t for t in texts if norm(t) not in {norm(x) for x in T["texts"]}]
if extra:
    print("  other text in SVG:", extra[:20])
