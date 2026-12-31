# LoRA Studio - install a training backend (torch wheel + deps)
#
#   .\setup\install_backend.ps1 -Backend xpu      # Intel Xe3 iGPU / Arc (XPU)
#   .\setup\install_backend.ps1 -Backend cu130    # NVIDIA CUDA 13.0  (torch 2.14.1+cu130)
#   .\setup\install_backend.ps1 -Backend cu126    # NVIDIA CUDA 12.6  (torch 2.14.1+cu126)
#   .\setup\install_backend.ps1 -Backend cu118    # NVIDIA CUDA 11.8  (torch 2.7.1+cu118, old cards)
#   .\setup\install_backend.ps1 -Backend cpu      # CPU fallback
#   .\setup\install_backend.ps1                   # auto: nvidia-smi -> cu126, otherwise xpu
#
# Options:
#   -Python <exe>      use this python instead of creating .venv
#   -NoVenv            install into the python found on PATH (no .venv)
#   -TorchVersion <v>  override pinned torch version, e.g. "2.14.1+cu130" or "latest"
#   -Force             reinstall even if a matching torch build is already present

param(
    [ValidateSet('auto','xpu','cu130','cu126','cu118','cpu')]
    [string]$Backend = 'auto',
    [string]$TorchVersion = '',
    [string]$Python = '',
    [switch]$NoVenv,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

$Specs = @{
    'xpu'   = @{ Index = 'https://download.pytorch.org/whl/xpu';   Torch = '2.14.1+xpu'   }
    'cu130' = @{ Index = 'https://download.pytorch.org/whl/cu130'; Torch = '2.14.1+cu130' }
    'cu126' = @{ Index = 'https://download.pytorch.org/whl/cu126'; Torch = '2.14.1+cu126' }
    'cu118' = @{ Index = 'https://download.pytorch.org/whl/cu118'; Torch = '2.7.1+cu118'  }
    'cpu'   = @{ Index = 'https://download.pytorch.org/whl/cpu';   Torch = '2.14.1+cpu'   }
}

# ---------- 1) pick python ----------
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$Py = ''
if ($Python) {
    $Py = $Python
} elseif (-not $NoVenv -and (Test-Path $VenvPy)) {
    $Py = $VenvPy
} elseif (-not $NoVenv) {
    # create .venv with py launcher or python on PATH
    $VenvDir = Join-Path $Root '.venv'
    Write-Host "Creating venv -> $VenvDir"
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3 -m venv $VenvDir
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $VenvDir
    } else {
        throw "Python 3.10+ not found. Install Python first, or pass -Python <exe>."
    }
    if (-not (Test-Path $VenvPy)) { throw "venv creation failed" }
    $Py = $VenvPy
} else {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "python not found on PATH" }
    $Py = $cmd.Source
}
Write-Host "Python: $Py"
& $Py -c "import sys; print('Python', sys.version.split()[0])"

# ---------- 2) backend auto ----------
if ($Backend -eq 'auto') {
    $hasNv = $false
    try { $null = & nvidia-smi -L 2>$null; if ($LASTEXITCODE -eq 0) { $hasNv = $true } } catch {}
    if ($hasNv) { $Backend = 'cu126' } else { $Backend = 'xpu' }
    Write-Host "Backend auto -> $Backend"
}
$spec = $Specs[$Backend]
$Index = $spec.Index
$Torch = if ($TorchVersion) { $TorchVersion } else { $spec.Torch }
if ($Torch -eq 'latest') { $Torch = '' }

# ---------- 3) caches on app drive (avoid filling C:) ----------
$Tmp = Join-Path $Root 'cache\tmp'
$PipCache = Join-Path $Root 'cache\pip'
$Logs = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $Tmp, $PipCache, $Logs | Out-Null
$env:TEMP = $Tmp; $env:TMP = $Tmp
$env:PIP_CACHE_DIR = $PipCache
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:PYTHONIOENCODING = 'utf-8'

# ---------- 4) skip if matching build already installed ----------
$SkipTorch = $false
if (-not $Force) {
    $cur = & $Py -c "import importlib.metadata as m`ntry: print(m.version('torch'))`nexcept Exception: print('')" 2>$null
    $want = if ($Torch) { $Torch } else { $spec.Torch }
    if ($cur -and $cur -eq $want) {
        Write-Host "torch $cur is already installed, skip (use -Force to reinstall)"
        $SkipTorch = $true
    }
}

# ---------- 5) install torch from the right index ----------
$log = Join-Path $Logs "install-torch-$Backend.log"
$specPkg = if ($Torch) { "torch==$Torch" } else { 'torch' }
if (-not $SkipTorch) {
    Write-Host "Installing $specPkg from $Index"
    Write-Host "  (log: $log)"
    & $Py -m pip install --upgrade pip *> $null
    & $Py -m pip install --no-cache-dir --force-reinstall $specPkg --index-url $Index *>&1 |
        Tee-Object -FilePath $log | Select-Object -Last 15
    if ($LASTEXITCODE -ne 0 -and $Torch) {
        Write-Host "Pinned version failed, retrying with latest torch from $Index ..."
        & $Py -m pip install --no-cache-dir --force-reinstall torch --index-url $Index *>&1 |
            Tee-Object -FilePath $log -Append | Select-Object -Last 15
    }
    if ($LASTEXITCODE -ne 0) {
        Write-Host "torch install FAILED, see $log" -ForegroundColor Red
        exit 1
    }
}

# ---------- 6) project deps ----------
& $Py -m pip install -r (Join-Path $Root 'setup\requirements.txt') *>&1 |
    Tee-Object -FilePath (Join-Path $Logs 'install-deps.log') | Select-Object -Last 10

# ---------- 7) verify ----------
Write-Host "`nVerify:" -ForegroundColor Cyan
& $Py -c @"
import torch
print('torch', torch.__version__, '| cuda build:', torch.version.cuda or '-')
try:
    print('cuda available:', torch.cuda.is_available(),
          (torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''))
except Exception as e:
    print('cuda probe:', e)
try:
    x = getattr(torch, 'xpu', None)
    print('xpu available:', bool(x and x.is_available()),
          (x.get_device_name(0) if (x and x.is_available()) else ''))
except Exception as e:
    print('xpu probe:', e)
"@
Write-Host "`nDone. Start the app with start.bat (or: `"$Py`" app.py)" -ForegroundColor Green
