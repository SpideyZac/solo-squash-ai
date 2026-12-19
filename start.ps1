param([int]$Workers = 0, [double]$Minutes = 600, [double]$Grade = -1, [switch]$Fresh, [string]$Extra = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$pidFile = Join-Path $PSScriptRoot "train.pid"
if (Test-Path $pidFile) {
    $old = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
    if ($old) { "already running (pid $($old.Id)). Run .\stop.ps1 first."; exit 1 }
}
if (-not (Test-Path "game\current\sim.json")) { uv run game.py pull }
$resume = if ((Test-Path "runs\main\ckpt.pt") -and -not $Fresh) { "--resume" } else { "" }
$w = if ($Workers -gt 0) { "--workers $Workers" } else { "" }
New-Item -ItemType Directory -Force "runs\main" | Out-Null
$cmd = Join-Path $PSScriptRoot "runs\train.cmd"
@(
    "@echo off"
    "set `"PATH=$env:PATH`""
    "cd /d `"$PSScriptRoot`""
    "uv run train.py --minutes $Minutes --grade $Grade $w $resume $Extra > runs\main\train.log 2>&1"
) | Set-Content -Encoding ascii $cmd
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "cmd.exe /c `"$cmd`""; CurrentDirectory = $PSScriptRoot }
if ($r.ReturnValue -ne 0) { "failed to start (code $($r.ReturnValue))"; exit 1 }
$r.ProcessId | Set-Content $pidFile
"started pid $($r.ProcessId) grade $Grade $resume (resume keeps the checkpoint grade)"
"follow:  Get-Content runs\main\train.log -Tail 5 -Wait"
"stop:    .\stop.ps1"
