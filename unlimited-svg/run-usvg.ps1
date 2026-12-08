# Setup (first time), then: make the synthetic test scan, run Unlimited-SVG on it,
# and measure the result against the known geometry. Log: out\run.log
#   powershell -ExecutionPolicy Bypass -File .\run-usvg.ps1
$root = $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force "$root\out" | Out-Null
$log = "$root\out\run.log"
function Step($cmd) { & cmd /c "$cmd 2>&1" | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Write-Host; return $LASTEXITCODE }
if (-not (Test-Path "$root\venv\Scripts\python.exe")) {
    & powershell -ExecutionPolicy Bypass -File "$root\setup.ps1" 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
}
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
$env:HF_HUB_OFFLINE = '1'
$vpy = "$root\venv\Scripts\python.exe"
if ((Step "`"$vpy`" -u make_test.py") -ne 0) { Write-Host 'make_test failed'; exit 1 }
if ((Step "`"$vpy`" -u usvg_infer.py test_scan.png --max-tokens 12000") -ne 0) { Write-Host 'inference failed; see out\run.log'; exit 1 }
Step "`"$vpy`" -u eval_svg.py out\test_scan.svg test_truth.json" | Out-Null
Write-Host "`nDone. Open out\test_scan.svg in a browser to look at it."
