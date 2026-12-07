# AI MATTE - removes the plugin (UNINSTALL.bat runs this with -All). Asks for administrator rights by itself.
#   powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1          # plugin only
#   powershell -ExecutionPolicy Bypass -File scripts\uninstall.ps1 -All     # also asks to delete the AI server, logs and baked mattes
# The downloaded AI models stay in %USERPROFILE%\.cache\huggingface\hub (other AI tools may share
# them); delete the models--hustvl--vitmatte*, models--facebook--sam* and
# models--IDEA-Research--grounding-dino* folders there to free that space too.
param([switch]$All)
$ErrorActionPreference = 'Stop'

if ($All) {
    $dir = Join-Path $env:USERPROFILE 'FreeAiMatte'
    if (Test-Path $dir) {
        Write-Host "This deletes $dir (AI server, logs and any baked mattes in its cache folder)."
        if ((Read-Host 'Type YES to delete it') -eq 'YES') {
            Get-Process python -ErrorAction SilentlyContinue |
                Where-Object { $_.Path -like "$dir\*" } | Stop-Process -Force
            Remove-Item -Recurse -Force $dir
            Write-Host "Deleted $dir"
        } else { Write-Host 'Kept.' }
    }
}

$dst = Join-Path $env:CommonProgramFiles 'OFX\Plugins\FreeAiMatte.ofx.bundle'
if (-not (Test-Path $dst)) { Write-Host 'Plugin is not installed.'; return }
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Start-Process powershell -Verb RunAs -Wait -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', "Remove-Item -Recurse -Force '$dst'")
} else {
    Remove-Item -Recurse -Force $dst
}
if (Test-Path $dst) { Write-Host 'Close Nuke and Resolve, then run this again.' -ForegroundColor Yellow }
else { Write-Host 'AI MATTE plugin removed.' -ForegroundColor Green }
