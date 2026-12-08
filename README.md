# scan-to-vector

Two approaches to turning **scanned paper drawings** (no vectors, no text layer) into geometry you can snap to in CAD, tested side by side. There's also a fix for broken GPU convolutions on AMD's Windows ROCm PyTorch.

Context: stone shop drawings often arrive as flatbed scans of paper plans, crooked and off-scale. The goal was clean LINE/ARC geometry for a Fusion or AutoCAD underlay, not a trace made of a million little segments.

## 1. `tracer/`: classical line and arc fitting (no AI)

`trace_lines.py` finds the **center** of each stroke, fits long straight lines and true circular arcs through it, merges broken pieces, and extends neighbours to their exact corners. Output is a DXF of real `LINE` and `ARC` entities plus an overlay PNG for checking.

Pipeline: ink mask → drop text-sized blobs → keep strokes at least `--min-width` px (drops hatching and leaders) → skeleton paths (skan) → each run fitted as a line, using weighted least squares through *all* ink pixels so it lands on the true stroke centre, or as a circle, or split and retried → merge collinear and co-circular pieces → snap line-line and line-arc corners to exact intersections → DXF.

```
pip install -r tracer/requirements.txt
python tracer/trace_lines.py scan.png --dpi 300
# tunables: --thresh 110  --min-width 3  --min-len 25  --max-rms 1.6  --text-max 0.22
```

DXF units are inches **of paper** at the scan's dpi. Set the real scale in your CAD program.

**Synthetic test** (`unlimited-svg/example/test_scan.png`: a 48″ × 24″ panel with an R30 arched top and a 6″ hole, drawn at 40 px/in with 0.7° skew, blur and speckle; truth in `test_truth.json`):

| Feature | True | Traced |
|---|---|---|
| bottom edge | 48 | 47.998 |
| sides | 24 / 24 | 23.987 / 24.014 |
| arch | R30, 106.3° | R29.972, 106.5° |
| hole | Ø6 | Ø5.998 |

![tracer overlay](tracer/example/test_scan_trace_overlay.png)

Fitted lines are red, arcs green. A few letter strokes in the text survive the text filter.

**On a real, messy plan sheet** (half-size scan with hatching, section marks and hand markups), it traced the printed walls well. But lines cut by symbols came out split and slightly misaligned, freehand markups and some real walls were dropped, and thin pens were missed. Fully automatic tracing on sheets like that is a needle to thread. The human-in-the-loop route worked better: AutoCAD Raster Design with **Raster Snap** (Center/Corner/End) on a *bitonal* copy of the scan, so you pick the strokes and the software finds their centres. Tip: if Raster Design's IDEPTH flips polarity, Raster Snap lands between the lines; prepare a 1-bit TIFF yourself instead.

The tracer does better on clean single-silhouette images, such as a part photographed on a calibration plate.

## 2. `unlimited-svg/`: Baidu Unlimited-SVG on Windows + AMD

[Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT) is a roughly 3B-parameter MoE that *redraws* an image as SVG code. It uses a DeepSeek-OCR-style encoder on a 2048 px square input and writes integer coordinates on a 1024 grid. Officially it supports Linux + NVIDIA. `usvg_infer.py` adapts Baidu's `infer_hf.py` to run offline on Windows with AMD ROCm PyTorch:

- Stubs transformers' FSDP check (Windows ROCm torch has no `torch.distributed`).
- Uses a masked-loop MoE routing (`--stock-moe` switches back to Baidu's).
- Runs the encoder's convolutions on the CPU in fp32 (see the GPU bug below).
- Crops the padded viewBox back to the input, so 1 SVG unit = 1 scan pixel, and renames duplicate element ids.
- Checks prefill for NaNs, prints progress, and stops on garbage instead of hanging.

`make_test.py` builds the synthetic scan. `eval_svg.py` measures an SVG against the truth in inches, both ways: are its lines real, and did it miss any.

```
powershell -ExecutionPolicy Bypass -File .\unlimited-svg\setup.ps1   # own venv: transformers 4.46.3 pinned by Baidu
powershell -ExecutionPolicy Bypass -File .\unlimited-svg\run-usvg.ps1
```

Put the model files from Hugging Face in `unlimited-svg/model/` first. The scripts never reach the Hub.

**Result on the synthetic panel** (505 tokens, 74 s on an RX 7800 XT): all 5 text labels were read exactly. Straight sides and dimension lines were mostly within 1/16″. The arch had the right shape but was drawn as 2 Béziers about 0.3–0.5″ off, and the bottom edge was up to 1″ off at one corner. **It's very good at reading a drawing and rough on exact geometry.** Its coordinate grid alone caps precision at the sheet width ÷ 1024. Example output is in `unlimited-svg/example/`.

## The AMD Windows ROCm conv bug

On `torch 2.9.1+rocm7.10.0` (AMD's gfx110X Windows wheels, tested on an RX 7800 XT / gfx1101), **GPU `Conv2d` returns wrong results and can corrupt later GPU work**, while matmul is fine. `unlimited-svg/diag_math.py` compares GPU against CPU for conv and matmul and shows it.

This is the known MIOpen GemmFwdRest regression, [ROCm/TheRock#2458](https://github.com/ROCm/TheRock/issues/2458), fixed upstream in ROCm/rocm-libraries PR #3364. Until your build includes that fix:

```
setx MIOPEN_DEBUG_CONV_GEMM 0
```

With that set, every conv in `diag_math.py` matched the CPU. It applies to any vision or image model on this stack. `usvg_infer.py`'s CPU-conv workaround still works without it.

## Credits

Built by [@awelton85](https://github.com/awelton85) together with Claude (Anthropic), which wrote the code. `usvg_infer.py` is adapted from Baidu's Unlimited-SVG inference script (MIT).
