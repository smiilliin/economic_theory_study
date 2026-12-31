$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS='1';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1'
$logs=Join-Path $PSScriptRoot 'research_results_stage3\logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$log=Join-Path $logs ("daily-"+(Get-Date -Format 'yyyyMMdd-HHmmss')+".log")
& (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') -B -m garch_entropy.stage3_daily *> $log
exit $LASTEXITCODE

