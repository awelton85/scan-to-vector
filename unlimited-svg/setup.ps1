# Unlimited-SVG lab setup (own venv: the model's code needs transformers 4.46.3,
# which would break the J-lens venv). Run:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = 'Continue'
$root = $PSScriptRoot
Set-Location $root
$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { Write-Host "Python 3.12 not found at $py"; exit 1 }
if (-not (Test-Path "$root\venv\Scripts\python.exe")) { & $py -m venv "$root\venv" }
$vpy = "$root\venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip

cmd /c "`"$vpy`" -c `"import torch, torchvision`" >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    & $vpy -m pip install --index-url https://repo.amd.com/rocm/whl/gfx110X-dgpu/ torch torchvision
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Release index failed; trying TheRock nightlies.'
        & $vpy -m pip install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ torch torchvision
    }
    if ($LASTEXITCODE -ne 0) { Write-Host 'Could not install ROCm torch/torchvision.'; exit 1 }
}
# Baidu's pins for the Transformers path (torch itself comes from AMD instead of 2.6.0)
& $vpy -m pip install transformers==4.46.3 tokenizers==0.20.3 huggingface_hub==0.36.0 `
    safetensors einops==0.8.2 addict==2.4.0 easydict==1.14 accelerate requests pillow numpy svgelements
if ($LASTEXITCODE -ne 0) { Write-Host 'Package install failed.'; exit 1 }

$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& $vpy -c "import torch, torchvision, transformers; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| transformers', transformers.__version__); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')"
