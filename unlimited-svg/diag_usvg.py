"""Step-by-step check of where the image goes non-finite in Unlimited-SVG on ROCm.
Replays the model's own preprocessing and encoder one step at a time and checks
each tensor two ways (on the GPU and after copying back to the CPU), so a faulty
GPU check can't fool us.
Usage: venv\\Scripts\\python.exe -u diag_usvg.py
"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import usvg_infer as U  # reuses the same loader and patches


def report(label, t):
    gpu_ok = bool(torch.isfinite(t).all())
    c = t.detach().float().cpu()
    cpu_ok = bool(torch.isfinite(c).all())
    nbad = int((~torch.isfinite(c)).sum())
    fin = c[torch.isfinite(c)]
    rng = f"[{fin.min():.3f}, {fin.max():.3f}]" if fin.numel() else "[none finite]"
    print(f"  {label:44s} {str(tuple(t.shape)):22s} {str(t.dtype):15s} {t.device.type:4s} "
          f"finite(gpu-check)={gpu_ok!s:5s} finite(cpu-check)={cpu_ok!s:5s} bad={nbad} range={rng}", flush=True)


def main():
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))
    model, tok = U.load_model()
    mod = sys.modules[type(model).__module__]
    transform = mod.BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)

    with Image.open(ROOT / "test_scan.png") as im:
        im = U.flatten_alpha(ImageOps.exif_transpose(im))
        padded = ImageOps.pad(im, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    print("\npreprocessing:")
    t32 = transform(padded); report("ToTensor+normalize (fp32, cpu)", t32)
    tbf = t32.to(torch.bfloat16); report("-> bf16 (cpu)", tbf)
    x = torch.stack([tbf], 0); report("stacked (cpu)", x)
    xg = x.cuda(); report("-> .cuda()", xg)
    xg2 = x.float().cuda().to(torch.bfloat16); report("-> via fp32 .cuda()", xg2)

    sam = model.model.sam_model
    print("\nSAM encoder, first layer:")
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            report("patch_embed(bf16 input) autocast", sam.patch_embed(xg))
        report("patch_embed(fp32 input) no autocast", sam.patch_embed(xg.float()))
        print("\nfull SAM encoder:")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            report("sam_model(x) autocast", sam(xg))
    print("\ndone")


if __name__ == "__main__":
    main()
