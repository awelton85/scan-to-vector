"""Make a synthetic print-shop scan with known geometry, for measuring Unlimited-SVG.

Draws a stone panel elevation (arched top, round hole, dimension strings),
then rotates it slightly, blurs and adds speckle like a flatbed scan.
Writes test_scan.png and test_truth.json (truth geometry in scan pixels).
Scale: 40 px per inch (so 1 px = 0.025").
"""
import json, math, random
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PPI = 40
W, H = 2600, 2000
ROT_DEG = 0.7          # scan skew
OX, OY = 300, 1530     # drawing origin (panel bottom-left) in px; +y up in inches

def P(x, y):           # inches -> px (before skew)
    return (OX + x * PPI, OY - y * PPI)

# geometry in inches
PANEL_W, PANEL_H, ARCH_R = 48.0, 24.0, 30.0
HOLE_C, HOLE_R = (24.0, 12.0), 3.0
# arch: circle through (0,24) and (48,24) with radius 30, center below
half = PANEL_W / 2
cy = PANEL_H - math.sqrt(ARCH_R**2 - half**2)   # 24 - 18 = 6
ARCH_C = (half, cy)
a0 = math.atan2(PANEL_H - cy, -half)             # left end
a1 = math.atan2(PANEL_H - cy, half)              # right end

def arch_pts(n=200):
    return [(ARCH_C[0] + ARCH_R * math.cos(a0 + (a1 - a0) * t / n),
             ARCH_C[1] + ARCH_R * math.sin(a0 + (a1 - a0) * t / n)) for t in range(n + 1)]

def seg_pts(a, b, step=0.05):
    n = max(2, int(math.dist(a, b) / step))
    return [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1)]

def circ_pts(c, r, n=240):
    return [(c[0] + r * math.cos(2 * math.pi * t / n), c[1] + r * math.sin(2 * math.pi * t / n)) for t in range(n + 1)]

polylines = {
    "panel_left":   seg_pts((0, 0), (0, PANEL_H)),
    "panel_bottom": seg_pts((0, 0), (PANEL_W, 0)),
    "panel_right":  seg_pts((PANEL_W, 0), (PANEL_W, PANEL_H)),
    "arch":         arch_pts(),
    "hole":         circ_pts(HOLE_C, HOLE_R),
    # dimension lines
    "dim_w":        seg_pts((0, -4), (PANEL_W, -4)),
    "dim_w_ext_l":  seg_pts((0, -1), (0, -5)),
    "dim_w_ext_r":  seg_pts((PANEL_W, -1), (PANEL_W, -5)),
    "dim_h":        seg_pts((-4, 0), (-4, PANEL_H)),
    "dim_h_ext_b":  seg_pts((-1, 0), (-5, 0)),
    "dim_h_ext_t":  seg_pts((-1, PANEL_H), (-5, PANEL_H)),
}
object_lines = ["panel_left", "panel_bottom", "panel_right", "arch", "hole"]
texts = ['48"', '24"', 'R30"', '6" DIA', 'ELEV. A']

img = Image.new("L", (W, H), 255)
d = ImageDraw.Draw(img)
for name, pts in polylines.items():
    d.line([P(*p) for p in pts], fill=0, width=4 if name in object_lines else 2)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 44)
except OSError:
    try:
        font = ImageFont.truetype("arial.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
def label(s, x, y):
    px, py = P(x, y); bb = d.textbbox((0, 0), s, font=font)
    d.rectangle([px - (bb[2]) / 2 - 6, py - bb[3] / 2 - 4, px + bb[2] / 2 + 6, py + bb[3] / 2 + 4], fill=255)
    d.text((px - bb[2] / 2, py - bb[3] / 2), s, fill=0, font=font)
label('48"', 24, -4); label('24"', -4, 12); label('R30"', 34, 30.5)
label('6" DIA', 24, 6.5); label('ELEV. A', 24, -9)

# skew about the image centre, like a sheet laid crooked on the glass
img = img.rotate(-ROT_DEG, resample=Image.BICUBIC, center=(W / 2, H / 2), fillcolor=255)
img = img.filter(ImageFilter.GaussianBlur(0.9))
rnd = random.Random(7)
px = img.load()
for _ in range(9000):
    x, y = rnd.randrange(W), rnd.randrange(H)
    px[x, y] = rnd.choice([0, 90, 170])
img.convert("RGB").save("test_scan.png")

# truth in final scan pixels (apply the same rotation)
th = math.radians(ROT_DEG); cx, cy0 = W / 2, H / 2
def skew(p):
    x, y = p[0] - cx, p[1] - cy0
    return (cx + x * math.cos(th) - y * math.sin(th), cy0 + x * math.sin(th) + y * math.cos(th))
truth = {name: [skew(P(*p)) for p in pts] for name, pts in polylines.items()}
json.dump({"ppi": PPI, "size": [W, H], "rotation_deg": ROT_DEG, "object_lines": object_lines,
           "texts": texts, "polylines": truth}, open("test_truth.json", "w"))
print("wrote test_scan.png and test_truth.json")
