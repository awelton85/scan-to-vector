"""Run Baidu Unlimited-SVG locally on one or more images (ROCm/Windows version).

Based on Baidu's infer_hf.py, with these changes:
  - loads the model from .\\model (no Hub download; offline)
  - crops the SVG viewBox back to the real image area (inputs are padded to a
    2048 square with gray bars) and sets width/height to the input's pixel size,
    so 1 SVG unit = 1 scan pixel
  - renames duplicate element ids (strict SVG readers drop repeats)
  - prints time and output size
Usage: venv\\Scripts\\python.exe -u usvg_infer.py image1.png [image2.png ...] [--out outdir]
"""
import argparse, os, re, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer
import transformers.generation.utils as _gen_utils

# AMD's Windows torch is built without torch.distributed; transformers 4.46's
# generate() imports FSDP just to ask "is this a sharded model?". It isn't.
_gen_utils.is_fsdp_managed_module = lambda module: False


# ---- ROCm workarounds / diagnostics -------------------------------------
_diag = {"nan_reported": False, "bad_idx_reported": False, "checks_left": 5}


def _safe_moe_infer(self, x, topk_ids, topk_weight):
    """Drop-in for DeepseekV2MoE.moe_infer: same math, but loops over experts
    with explicit masks instead of the scatter/argsort bookkeeping, and checks
    the router's expert indices before using them."""
    n_exp = len(self.experts)
    bad = None
    if _diag["checks_left"] > 0:
        bad = (topk_ids < 0) | (topk_ids >= n_exp)
    if bad is not None and bad.any():
        if not _diag["bad_idx_reported"]:
            print(f"  DIAG: router gave {int(bad.sum())} out-of-range expert ids "
                  f"(min {int(topk_ids.min())}, max {int(topk_ids.max())}); "
                  f"input has NaN: {bool(torch.isnan(x).any())}", flush=True)
            _diag["bad_idx_reported"] = True
        topk_weight = topk_weight.masked_fill(bad, 0)
        topk_ids = topk_ids.clamp(0, n_exp - 1)
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for i in torch.unique(topk_ids).tolist():
        rows, slots = (topk_ids == i).nonzero(as_tuple=True)
        y = self.experts[i](x[rows]).float() * topk_weight[rows, slots].unsqueeze(-1).float()
        out.index_add_(0, rows, y)
    return out.to(x.dtype)


def _nan_hook(name):
    def hook(module, inputs, output):
        if _diag["nan_reported"] or _diag["checks_left"] <= 0:
            return
        t = output[0] if isinstance(output, (tuple, list)) else output
        if torch.is_tensor(t) and t.is_floating_point() and not torch.isfinite(t).all():
            src = inputs[0] if inputs and torch.is_tensor(inputs[0]) else None
            fin = "n/a" if src is None or not src.is_floating_point() else bool(torch.isfinite(src).all())
            print(f"  DIAG: first non-finite values come out of {name} (its input finite: {fin})", flush=True)
            _diag["nan_reported"] = True
    return hook


class Progress:
    """Logits processor that only reports: tokens so far, speed, and the tail
    of the text, so a run that is looping or stuck is visible."""
    def __init__(self, tok, every=250):
        self.tok, self.every, self.t0, self.start = tok, every, None, None

    def __call__(self, input_ids, scores):
        if self.t0 is None:
            if _diag["nan_reported"]:
                raise RuntimeError("NaN in the image encoder; stopping instead of generating garbage.")
            self.t0, self.start = time.time(), input_ids.shape[1]
            _diag["checks_left"] = 0          # prefill done: stop the NaN/route checks
            print("  generating...", flush=True)
        n = input_ids.shape[1] - self.start
        if n and n % self.every == 0:
            ids = [i for i in input_ids[0, -60:].tolist() if 0 <= i < len(self.tok)]
            tail = self.tok.decode(ids).replace("\n", " ")
            print(f"  {n:6d} tokens  {n / (time.time() - self.t0):5.1f} tok/s  ...{tail[-110:]}", flush=True)
        return scores


def _cpu_conv(conv):
    """Run a conv on the CPU in fp32 and hand the result back to the GPU.
    GPU convolution gives wrong numbers on this ROCm build (self-test at startup);
    the encoder only has a handful of convs, run once per image, so this is cheap."""
    import copy
    cpu = copy.deepcopy(conv).float().cpu()
    def forward(x):
        with torch.autocast("cuda", enabled=False):
            return cpu(x.detach().float().cpu()).to(x.device)
    conv.forward = forward


def patch_model(model):
    bad_w = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    print(f"weights check: {'all finite' if not bad_w else 'NON-FINITE in ' + ', '.join(bad_w[:5])}", flush=True)
    n_conv = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d):
            _cpu_conv(m); n_conv += 1
    print(f"{n_conv} vision convs moved to CPU (fp32)", flush=True)
    n_moe = 0
    for name, m in model.named_modules():
        if hasattr(m, "moe_infer") and hasattr(m, "experts") and not STOCK_MOE:
            m.moe_infer = _safe_moe_infer.__get__(m)
            n_moe += 1
        if name.count(".") <= 3 and len(list(m.children())) > 0:
            m.register_forward_hook(_nan_hook(name or "model"))
    print(f"patched {n_moe} MoE layers; NaN watch on", flush=True)

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
SIDE = 2048
MAX_NEW = 30000
STOCK_MOE = "--stock-moe" in sys.argv  # use Baidu's original expert routing (faster?)


def flatten_alpha(image):
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    options = {"low_cpu_mem_usage": True}
    weights = list(MODEL.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(weights[0], framework="pt", device="cpu") as shard:
            if shard.metadata() is None:
                options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
    model = AutoModel.from_pretrained(
        MODEL, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
    ).eval().cuda()
    original = model.generate

    def generate(*a, **kw):
        kw.pop("temperature", None)
        kw.update(max_new_tokens=MAX_NEW, no_repeat_ngram_size=0, do_sample=False, repetition_penalty=1)
        from transformers import LogitsProcessorList
        procs = kw.get("logits_processor") or LogitsProcessorList()
        procs.append(Progress(tok))
        kw["logits_processor"] = procs
        return original(*a, **kw)
    model.generate = generate
    patch_model(model)
    return model, tok


def fix_svg(svg, w, h):
    """Crop the padded square back to the image and make 1 unit = 1 input pixel."""
    m = re.search(r'viewBox="([^"]+)"', svg)
    if m:
        vx, vy, vw, vh = [float(v) for v in m.group(1).replace(",", " ").split()]
    else:
        vx = vy = 0.0
        mw = re.search(r'<svg\b[^>]*\bwidth="([\d.]+)', svg); mh = re.search(r'<svg\b[^>]*\bheight="([\d.]+)', svg)
        vw = float(mw.group(1)) if mw else SIDE; vh = float(mh.group(1)) if mh else SIDE
    s = SIDE / max(w, h)                      # input px -> padded px
    nw, nh = w * s, h * s
    ox, oy = (SIDE - nw) / 2, (SIDE - nh) / 2
    kx, ky = vw / SIDE, vh / SIDE             # padded px -> svg units
    box = f'{vx + ox * kx:.3f} {vy + oy * ky:.3f} {nw * kx:.3f} {nh * ky:.3f}'
    head_end = svg.index(">")
    head = svg[:head_end]
    head = re.sub(r'\s(viewBox|width|height)="[^"]*"', "", head)
    head += f' viewBox="{box}" width="{w}" height="{h}" preserveAspectRatio="none"'
    svg = head + svg[head_end:]
    # de-duplicate ids
    seen = {}
    def rid(mm):
        i = mm.group(1)
        seen[i] = seen.get(i, 0) + 1
        return mm.group(0) if seen[i] == 1 else f'id="{i}_dup{seen[i]}"'
    return re.sub(r'id="([^"]+)"', rid, svg), sum(v - 1 for v in seen.values())


def run(model, tok, image_path, out_dir):
    image_path = Path(image_path)
    with Image.open(image_path) as im:
        im = flatten_alpha(ImageOps.exif_transpose(im))
        w, h = im.size
        with TemporaryDirectory() as tmp:
            prepared = Path(tmp) / "input.png"
            ImageOps.pad(im, (SIDE, SIDE), method=Image.Resampling.BICUBIC, color=(127, 127, 127)).save(prepared)
            t0 = time.time()
            with torch.inference_mode():
                raw = model.infer(tok, prompt="<image> SVG:", image_file=str(prepared), output_path=tmp,
                                  base_size=SIDE, image_size=SIDE, crop_mode=False, eval_mode=True)
            dt = time.time() - t0
    stem = out_dir / image_path.stem
    Path(f"{stem}.raw.txt").write_text(raw, encoding="utf-8")
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    ntok = len(tok.encode(raw))
    if m is None:
        print(f"  {image_path.name}: INCOMPLETE SVG after {dt:.0f}s ({ntok} tokens). See {stem}.raw.txt")
        return False
    svg, dups = fix_svg(m.group(), w, h)
    try:
        ElementTree.fromstring(svg)
        valid = "valid XML"
    except ElementTree.ParseError as e:
        valid = f"XML ERROR: {e}"
    Path(f"{stem}.svg").write_text(svg, encoding="utf-8")
    print(f"  {image_path.name}: {dt:.0f}s, {ntok} tokens ({ntok / max(dt, 1e-9):.0f} tok/s), "
          f"{valid}, {dups} duplicate ids renamed -> {stem}.svg")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--max-tokens", type=int, default=30000)
    ap.add_argument("--stock-moe", action="store_true", help="use Baidu's original MoE routing")
    a = ap.parse_args()
    global MAX_NEW
    MAX_NEW = a.max_tokens
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
    if not torch.cuda.is_available():
        sys.exit("No GPU visible to torch; stopping.")
    # The image tensor arrives NaN at the encoder's first layer. Test the suspect:
    # copying a bf16 tensor from CPU to this GPU.
    probe = (torch.rand(3, 2048, 2048) * 2 - 1).to(torch.bfloat16)
    direct = probe.cuda()
    via32 = probe.float().cuda().to(torch.bfloat16)
    ok_direct = bool(torch.isfinite(direct).all()) and torch.equal(direct.cpu(), probe)
    ok_via32 = bool(torch.isfinite(via32).all()) and torch.equal(via32.cpu(), probe)
    print(f"bf16 CPU->GPU copy: direct {'OK' if ok_direct else 'CORRUPT'}, via fp32 {'OK' if ok_via32 else 'CORRUPT'}", flush=True)
    if not ok_direct:
        _orig_cuda = torch.Tensor.cuda
        def _cuda(self, *a, **kw):
            if self.dtype == torch.bfloat16 and self.device.type == "cpu":
                return _orig_cuda(self.float(), *a, **kw).to(torch.bfloat16)
            return _orig_cuda(self, *a, **kw)
        torch.Tensor.cuda = _cuda
        print("  -> routing bf16 uploads through fp32", flush=True)
    # Self-tests: does the GPU get the same answer as the CPU?
    # GPU convolution is broken on this ROCm build (wrong results, and it seems to
    # corrupt GPU state for later ops), so it is never run here: the model's convs
    # go to the CPU. diag_math.py has the evidence. Matmul sanity check only:
    torch.manual_seed(0)
    ma, mb = torch.randn(16384, 1280), torch.randn(1280, 1280)
    ref = ma @ mb
    for dt in (torch.float32, torch.bfloat16):
        got = (ma.to(dt).cuda() @ mb.to(dt).cuda()).float().cpu()
        rel = ((got - ref).abs().max() / ref.abs().max()).item()
        print(f"GPU matmul {str(dt)[6:]:8s} vs CPU: max rel error {rel:.3g} ({'OK' if rel < 0.03 else 'WRONG'})", flush=True)
        if rel >= 0.03:
            sys.exit("GPU matmul is wrong too; the model can't run on this GPU stack. Stopping.")
    t0 = time.time()
    model, tok = load_model()
    print(f"model loaded in {time.time() - t0:.0f}s, VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    ok = all([run(model, tok, p, out) for p in a.images])  # run every image even if one fails
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
