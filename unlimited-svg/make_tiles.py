"""Split a scan into overlapping tiles so each tile gets the model's full 2048 px / 1024-unit grid.
Writes <stem>_r<row>c<col>.png plus <stem>_tiles.json with each tile's pixel offset.
Usage: python make_tiles.py sheet.jpg [--rows 2 --cols 2 --overlap 0.08] [--out dir]
"""
import argparse, json
from pathlib import Path
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("image"); ap.add_argument("--rows", type=int, default=2); ap.add_argument("--cols", type=int, default=2)
ap.add_argument("--overlap", type=float, default=0.08); ap.add_argument("--out", default=None)
a = ap.parse_args()
src = Path(a.image); out = Path(a.out) if a.out else src.parent / (src.stem + "_tiles"); out.mkdir(parents=True, exist_ok=True)
im = Image.open(src); W, H = im.size
tw, th = W / a.cols, H / a.rows
ox, oy = tw * a.overlap, th * a.overlap
tiles = []
for r in range(a.rows):
    for c in range(a.cols):
        x0, y0 = max(0, int(c * tw - ox)), max(0, int(r * th - oy))
        x1, y1 = min(W, int((c + 1) * tw + ox)), min(H, int((r + 1) * th + oy))
        name = f"{src.stem}_r{r}c{c}.jpg"
        im.crop((x0, y0, x1, y1)).convert("RGB").save(out / name, quality=95)
        tiles.append({"file": name, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
json.dump({"source": src.name, "size": [W, H], "tiles": tiles}, open(out / f"{src.stem}_tiles.json", "w"), indent=1)
print(f"{len(tiles)} tiles -> {out}")
