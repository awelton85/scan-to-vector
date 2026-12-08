"""Does reading results back from the GPU return the right numbers?

Fills GPU tensors with known values (computed on the GPU), copies them back,
and compares with the same values computed on the CPU. Runs before and after
loading Unlimited-SVG (skip the model with --no-model, e.g. in the J-lens venv).
Usage:
  venv\\Scripts\\python.exe -u diag_d2h.py
  <another venv>\\python.exe -u diag_d2h.py --no-model
"""
import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch

SIZES = [1, 7, 1000, 1_000_003, 12_582_912, 40_000_000]


def test(label):
    print(f"\n{label}")
    for n in SIZES:
        for dt in (torch.float32, torch.bfloat16, torch.int64):
            g = (torch.arange(n, device="cuda", dtype=torch.float64) % 997 - 498).to(dt)
            want = (torch.arange(n, dtype=torch.float64) % 997 - 498).to(dt)
            got = g.cpu()
            ok = torch.equal(got, want)
            # scalar readback of a GPU-side reduction, the path .item()/bool() use
            s_gpu = float(g.double().sum().item())
            s_cpu = float(want.double().sum())
            bad = "" if ok else f"  mismatches={int((got != want).sum())}"
            print(f"  n={n:>10,} {str(dt):15s} copy {'OK ' if ok else 'BAD'}  "
                  f"sum gpu={s_gpu:.0f} cpu={s_cpu:.0f} {'OK' if s_gpu == s_cpu else 'BAD'}{bad}", flush=True)
            del g


def main():
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "| python", sys.executable)
    test("before loading any model:")
    if "--no-model" not in sys.argv:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import usvg_infer as U
        model, tok = U.load_model()
        print(f"model loaded, VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
        test("after loading Unlimited-SVG:")
    print("\ndone")


if __name__ == "__main__":
    main()
