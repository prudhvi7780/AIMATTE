# For developers: compiles the plugin with Visual Studio 2022 (Desktop development with C++) and
# puts the new FreeAiMatte.ofx.bundle next to SETUP.bat. Then run SETUP.bat to install it.
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1
param([string]$BuildDir = (Join-Path $env:USERPROFILE 'FreeAiMatte\build'))  # short path: MSBuild has a 260-char limit
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

# OpenFX headers (BSD-3). They ship in third_party\openfx; fetch them only if that folder is missing.
$ofx = Join-Path $root 'third_party\openfx'
if (-not (Test-Path (Join-Path $ofx 'include\ofxCore.h'))) {
    $tmp = Join-Path $env:TEMP 'aimatte_openfx'   # short path: deep paths can break git
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    git clone --depth 1 https://github.com/AcademySoftwareFoundation/openfx.git $tmp
    if ($LASTEXITCODE) { throw 'git clone of OpenFX failed (is Git installed?)' }
    New-Item -ItemType Directory -Force $ofx | Out-Null
    Copy-Item -Recurse (Join-Path $tmp 'include') $ofx
    Copy-Item (Join-Path $tmp 'LICENSE*') $ofx
    Remove-Item -Recurse -Force $tmp
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw 'Visual Studio / Build Tools 2022 not found.' }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Install the "Desktop development with C++" workload.' }
$cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path $cmake)) { $cmake = 'cmake' }

& $cmake -S (Join-Path $root 'plugin') -B $BuildDir -A x64
if ($LASTEXITCODE) { throw 'CMake configure failed' }
& $cmake --build $BuildDir --config Release
if ($LASTEXITCODE) { throw 'Build failed' }
# Replace the prebuilt bundle next to SETUP.bat.
$dst = Join-Path $root 'FreeAiMatte.ofx.bundle'
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
Copy-Item -Recurse (Join-Path $BuildDir 'FreeAiMatte.ofx.bundle') $dst
Write-Host "Built: $dst"
