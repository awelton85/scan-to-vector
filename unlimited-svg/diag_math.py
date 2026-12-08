"""GPU vs CPU arithmetic check: matmul at several shapes/dtypes, plus convs.
Run with each venv's python to compare. No model needed.
  venv\\Scripts\\python.exe -u diag_math.py
  <another venv>\\python.exe -u diag_math.py
"""
import os, sys
import torch

print("python", sys.executable)
print("torch", torch.__version__, "| hip", torch.version.hip, "|", torch.cuda.get_device_name(0))
print("torch dir", os.path.dirname(torch.__file__))
hits = [p for p in os.environ.get("PATH", "").split(";") if any(k in p.lower() for k in ("rocm", "hip", "therock", "amd"))]
print("ROCm-ish PATH entries:", hits or "none")
for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "PYTORCH_ROCM_ARCH", "HIPBLASLT_ALLOW_TF32"):
    if os.environ.get(k):
        print(f"{k}={os.environ[k]}")
print("allow_tf32 matmul:", torch.backends.cuda.matmul.allow_tf32, "| cudnn:", torch.backends.cudnn.allow_tf32)


def rel(got, ref):
    return ((got.float().cpu() - ref).abs().max() / ref.abs().max()).item()


torch.manual_seed(0)
print("\nmatmul (max relative error, OK < 0.03):")
for (m, k, n) in [(8, 64, 64), (17, 2048, 2048), (512, 2048, 2048), (1024, 1280, 1280), (16384, 1280, 1280), (4096, 4096, 4096)]:
    a, b = torch.randn(m, k), torch.randn(k, n)
    ref = a @ b
    row = []
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        e = rel(a.to(dt).cuda() @ b.to(dt).cuda(), ref)
        row.append(f"{str(dt)[6:]} {e:.3g} {'OK' if e < 0.03 else 'BAD'}")
    print(f"  {m:>5}x{k:<5}@{k:>5}x{n:<5}  " + "  |  ".join(row), flush=True)

print("\nlinear layer (what transformer models actually call):")
lin = torch.nn.Linear(2048, 2048)
x = torch.randn(64, 2048)
ref = lin(x).detach()
for dt in (torch.float32, torch.bfloat16):
    e = rel(lin.to(dt).cuda()(x.to(dt).cuda()).detach(), ref); lin.float().cpu()
    print(f"  {str(dt)[6:]:9s} {e:.3g} {'OK' if e < 0.03 else 'BAD'}")

print("\nconv2d:")
for (cin, cout, ks, hw) in [(3, 16, 3, 64), (3, 768, 16, 256), (3, 768, 16, 2048), (256, 512, 3, 64)]:
    conv = torch.nn.Conv2d(cin, cout, ks, ks if ks == 16 else 1)
    x = torch.rand(1, cin, hw, hw) * 2 - 1
    ref = conv(x).detach()
    e = rel(conv.cuda()(x.cuda()).detach(), ref)
    print(f"  {cin}->{cout} k{ks} on {hw}x{hw}: {e:.3g} {'OK' if e < 0.03 else 'BAD'}", flush=True)
print("\ndone")
