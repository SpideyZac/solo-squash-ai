Set-Location $PSScriptRoot
$pidFile = Join-Path $PSScriptRoot "train.pid"
if (Test-Path $pidFile) {
    taskkill /PID ([int](Get-Content $pidFile)) /T /F 2>$null | Out-Null
    Remove-Item $pidFile
}
$left = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine -like "*train.py*" -or $_.CommandLine -like "*sim\worker.mjs*" -or $_.CommandLine -like "*sim/worker.mjs*") -and $_.ProcessId -ne $PID }
foreach ($p in $left) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
"stopped ($(@($left).Count) leftover processes killed). ckpt.pt is saved every iteration; .\start.ps1 resumes."
