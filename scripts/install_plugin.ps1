# AI MATTE - installs the OFX plugin (SETUP.bat runs this) into C:\Program Files\Common Files\OFX\Plugins,
# the folder DaVinci Resolve and Nuke both read. Asks for administrator rights by itself.
#   powershell -ExecutionPolicy Bypass -File scripts\install_plugin.ps1
# Options:
#   -Bundle   path of FreeAiMatte.ofx.bundle (default: the AI MATTE folder, else the build folder)
param([string]$Bundle = '')
$ErrorActionPreference = 'Stop'

if (-not $Bundle) {
    $Bundle = Join-Path (Split-Path -Parent $PSScriptRoot) 'FreeAiMatte.ofx.bundle'
    if (-not (Test-Path $Bundle)) { $Bundle = Join-Path $env:USERPROFILE 'FreeAiMatte\build\FreeAiMatte.ofx.bundle' }
}
$Bundle = (Resolve-Path $Bundle -ErrorAction SilentlyContinue).Path
if (-not $Bundle -or -not (Test-Path (Join-Path $Bundle 'Contents\Win64\FreeAiMatte.ofx'))) {
    throw 'FreeAiMatte.ofx.bundle not found next to SETUP.bat. Download AI MATTE again, or build it with scripts\build.ps1.'
}

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host 'Asking for administrator rights (click Yes)...'
    $p = Start-Process powershell -Verb RunAs -Wait -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Bundle', "`"$Bundle`"")
    if ($p.ExitCode) { throw "Install failed (exit $($p.ExitCode))." }
    Write-Host 'AI MATTE plugin installed.' -ForegroundColor Green
    return
}

try {
    $dst = Join-Path $env:CommonProgramFiles 'OFX\Plugins\FreeAiMatte.ofx.bundle'
    $win = Join-Path $dst 'Contents\Win64'
    New-Item -ItemType Directory -Force $win | Out-Null
    # Copies left by earlier updates: delete those no host has open any more.
    Get-ChildItem $win -Filter 'FreeAiMatte.ofx.old*' -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue }
    # An open Nuke/Resolve keeps the plugin file locked. Windows still allows renaming it,
    # so move it aside; the host keeps using the old copy until it restarts.
    $ofx = Join-Path $win 'FreeAiMatte.ofx'
    if (Test-Path $ofx) { Rename-Item $ofx ("FreeAiMatte.ofx.old" + (Get-Date -Format yyyyMMddHHmmss)) }
    Copy-Item -Recurse -Force (Join-Path $Bundle '*') $dst
    Write-Host "Installed to $dst" -ForegroundColor Green
    Write-Host 'Restart Nuke / Resolve if they are open.'
} catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    Start-Sleep 8
    exit 1
}
