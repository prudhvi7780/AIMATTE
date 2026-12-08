# AI MATTE - AI server setup. SETUP.bat runs this; you normally don't start it yourself.
# Installs Python 3.12 if needed, the AI libraries (PyTorch CUDA 12.8) and the AI models.
# Options:
#   -SkipModels   do not download the AI models now (they download on the first render)
#   -Sam3         also download SAM 3 (needs approved access on Hugging Face + hf auth login)
#   -NoSam31      do not install the SAM 3.1 tracker (Tracker Model = SAM 3.1, about 3.5 GB more)
#   -NoMatAnyone2 do not install the optional MatAnyone 2 refiner (Refiner Model = MatAnyone 2, 0.15 GB)
#   -InstallDir   where the server goes (default %USERPROFILE%\FreeAiMatte; the plugin looks there)
param(
    [switch]$SkipModels,
    [switch]$Sam3,
    [switch]$NoSam31,
    [switch]$NoMatAnyone2,
    [string]$InstallDir = (Join-Path $env:USERPROFILE 'FreeAiMatte')
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # much faster downloads in Windows PowerShell
$root = Split-Path -Parent $PSScriptRoot
$Sam31Commit = '31cb7e624e4fe95301b1be1d4e809111593d2e45'   # facebookresearch/sam3, tested with AI MATTE
$Ma2Commit = '0079197acd6d16a741f71558809c06c586c579e0'     # pq-yang/MatAnyone2, tested with AI MATTE

function Step($n, $text) { Write-Host ""; Write-Host "[$n/6] $text" -ForegroundColor Cyan }
function Warn($text) { Write-Host "  WARNING: $text" -ForegroundColor Yellow }
function Ok($text) { Write-Host "  $text" -ForegroundColor Green }

# 1. GPU ---------------------------------------------------------------------------------
Step 1 'Checking the graphics card'
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {
    Warn 'No NVIDIA driver found. AI MATTE needs an NVIDIA graphics card (6 GB or more).'
    Warn 'Without one it runs on the CPU: it works, but each frame takes minutes.'
} else {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | Select-Object -First 1)
    $name, $mem, $drv = $gpu -split ',\s*'
    $gb = [math]::Round([double]$mem / 1024, 1)
    Ok "$name, $gb GB, driver $drv"
    if ($gb -lt 5.5) { Warn "This card has $gb GB. AI MATTE needs at least 6 GB of graphics memory." }
    elseif ($gb -lt 7.5) { Warn "$gb GB works with the defaults; keep Working Size at 1920 or lower and close other GPU apps." }
    if ([double]($drv -split '\.')[0] -lt 570) {
        Warn "Driver $drv is too old. Update the NVIDIA driver to 570 or newer (NVIDIA App > Drivers), then run SETUP.bat again."
    }
}

# 2. Python ------------------------------------------------------------------------------
Step 2 'Python 3.12'
function Find-Python {
    $tries = @(
        @{ exe = (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'); arg = $null },
        @{ exe = 'py'; arg = '-3.12' }, @{ exe = 'py'; arg = '-3.11' }, @{ exe = 'py'; arg = '-3.13' },
        @{ exe = 'py'; arg = '-3.10' }, @{ exe = 'python'; arg = $null })
    foreach ($t in $tries) {
        if (-not (Get-Command $t.exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $a = @(); if ($t.arg) { $a += $t.arg }
            $v = & $t.exe @a -c "import sys; print('%d.%d' % sys.version_info[:2]); print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $v -and $v.Count -ge 2) {
                $ver = [version]$v[0]
                if ($ver -ge [version]'3.10' -and $ver -le [version]'3.13') { return $v[1] }
            }
        } catch { }
    }
    return $null
}
$pyExe = Find-Python
if (-not $pyExe) {
    # Not installed: get the official Python 3.12 installer from python.org and install it for
    # this user only (no admin rights, does not touch other Python installs or PATH).
    $url = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
    $tmp = Join-Path $env:TEMP 'aimatte-python-3.12.10-amd64.exe'
    Write-Host '  Python not found: downloading Python 3.12 from python.org (27 MB)...'
    Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
    $sig = Get-AuthenticodeSignature $tmp
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        Remove-Item $tmp -Force
        throw 'The downloaded Python installer is not signed by the Python Software Foundation. Install Python 3.12 yourself from https://www.python.org/downloads/ and run SETUP.bat again.'
    }
    Write-Host '  Installing Python 3.12 for this user (1-2 minutes)...'
    $p = Start-Process $tmp -Wait -PassThru -ArgumentList '/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=0', 'Include_test=0', 'Shortcuts=0'
    Remove-Item $tmp -Force -ErrorAction SilentlyContinue
    if ($p.ExitCode -ne 0) { throw "Python install failed (code $($p.ExitCode)). Install Python 3.12 from https://www.python.org/downloads/ and run SETUP.bat again." }
    $pyExe = Find-Python
    if (-not $pyExe) { throw 'Python was installed but cannot be found. Restart the PC and run SETUP.bat again.' }
}
Ok "Using $pyExe"

# 3. Server files ------------------------------------------------------------------------
Step 3 'Copying the AI server'
$srv = Join-Path $InstallDir 'server'
New-Item -ItemType Directory -Force $srv | Out-Null
Copy-Item (Join-Path $root 'server\*.py') $srv -Force
Copy-Item (Join-Path $root 'server\requirements*.txt') $srv -Force
# Keep settings typed into start_server.bat: copy it only the first time.
if (-not (Test-Path (Join-Path $srv 'start_server.bat'))) { Copy-Item (Join-Path $root 'server\start_server.bat') $srv }
Ok $srv

# 4. Python environment ------------------------------------------------------------------
Step 4 'Installing PyTorch (CUDA 12.8) and the AI libraries (about 5 GB; 5-20 minutes)'
$venvPy = Join-Path $srv '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
    & $pyExe -m venv (Join-Path $srv '.venv')
    if ($LASTEXITCODE) { throw 'Could not create the Python environment.' }
}
& $venvPy -m pip install --upgrade pip --quiet --disable-pip-version-check
if ($LASTEXITCODE) { throw 'pip upgrade failed (internet connection?). Run SETUP.bat again.' }
Write-Host '  PyTorch (about 2.8 GB)...'
& $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --disable-pip-version-check --progress-bar on
if ($LASTEXITCODE) { throw 'PyTorch install failed (internet connection?). Run SETUP.bat again: it continues where it stopped.' }
Write-Host '  AI libraries...'
& $venvPy -m pip install -r (Join-Path $srv 'requirements.txt') --quiet --disable-pip-version-check
if ($LASTEXITCODE) { throw 'Installing the AI libraries failed (internet connection?). Run SETUP.bat again.' }
if (-not $NoSam31) {
    # Meta's SAM 3.1 code, a fixed version (zip from GitHub: no git needed). --no-deps: its numpy<2 pin
    # would downgrade numpy for the other models; the tracker works with numpy 2.
    Write-Host '  SAM 3.1 tracker code...'
    & $venvPy -m pip install --no-deps --quiet --disable-pip-version-check "https://github.com/facebookresearch/sam3/archive/$Sam31Commit.zip"
    if (-not $LASTEXITCODE) {
        # pip writes a note about sam3's numpy<2 pin to stderr; Windows PowerShell 5.1 turns any
        # stderr line into an error under 'Stop', so let it pass here and check the exit code instead.
        $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & $venvPy -m pip install -r (Join-Path $srv 'requirements-sam31.txt') --quiet --disable-pip-version-check 2>$null
        $ErrorActionPreference = $eap
    }
    if ($LASTEXITCODE) { Warn 'SAM 3.1 tracker not installed (internet connection?). SAM 2.1 still works; run SETUP.bat again to retry.' }
}
if (-not $NoMatAnyone2) {
    # MatAnyone 2 (optional refiner, S-Lab License 1.0: non-commercial use). --no-deps: its list pulls in
    # demo tools (gradio, PySide6, an old huggingface_hub); the refiner needs only hydra-core and imageio.
    # Newer hatchling cannot build its package (a file is added twice), so it builds with 1.25.0.
    Write-Host '  MatAnyone 2 refiner code...'
    $eap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $venvPy -m pip install 'hatchling==1.25.0' --quiet --disable-pip-version-check 2>$null
    if (-not $LASTEXITCODE) {
        & $venvPy -m pip install --no-deps --no-build-isolation --quiet --disable-pip-version-check "https://github.com/pq-yang/MatAnyone2/archive/$Ma2Commit.zip" 2>$null
    }
    if (-not $LASTEXITCODE) {
        & $venvPy -m pip install -r (Join-Path $srv 'requirements-ma2.txt') --quiet --disable-pip-version-check 2>$null
    }
    $ErrorActionPreference = $eap
    if ($LASTEXITCODE) { Warn 'MatAnyone 2 not installed (internet connection?). The ViTMatte refiners still work; run SETUP.bat again to retry.' }
}

# 5. Check -------------------------------------------------------------------------------
Step 5 'Checking PyTorch and the GPU'
& $venvPy -c "import torch; ok = torch.cuda.is_available(); print('  PyTorch', torch.__version__, '| CUDA GPU:', torch.cuda.get_device_name(0) if ok else 'NOT FOUND (update the NVIDIA driver)')"
if ($LASTEXITCODE) { throw 'PyTorch does not start.' }

# 6. Models ------------------------------------------------------------------------------
Step 6 ('Downloading the AI models (about {0} GB, only the first time)' -f $(if ($NoSam31) { '3.0' } else { '6.5' }))
if ($SkipModels) {
    Ok 'Skipped: they download on the first render.'
} else {
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
    $env:TRANSFORMERS_VERBOSITY = 'error'
    $dmArgs = @('-I', (Join-Path $srv 'download_models.py'))
    if ($Sam3) { $dmArgs += '--sam3' }
    if (-not $NoSam31) { $dmArgs += '--sam31' }
    if (-not $NoMatAnyone2) { $dmArgs += '--ma2' }
    & $venvPy @dmArgs
    if ($LASTEXITCODE) { Warn 'Some models did not download. They will be fetched on the first render, or run SETUP.bat again.' }
}
Write-Host ""
Ok "AI server ready in $srv"
