param([switch]$Unregister)
$ErrorActionPreference='Stop'
$task='GARCHEntropyStage3Research'
$root=$PSScriptRoot
if($Unregister){
    if(Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue){Unregister-ScheduledTask -TaskName $task -Confirm:$false}
    return
}
if(Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue){Write-Host "Existing task preserved: $task";return}
$exe=Join-Path $root '.venv\Scripts\python.exe'
if(-not (Test-Path -LiteralPath $exe)){throw 'Project virtual environment missing'}
# 23:45 Korea time is 09:45 or 10:45 Eastern time in standard/daylight time.
# Local PC is Korea time; the Python guard enforces exchange local calendar/time.
$ps=Join-Path $root 'run_stage3_daily.ps1'
$action=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "'+$ps+'"') -WorkingDirectory $root
$trigger=New-ScheduledTaskTrigger -Daily -At '23:45'
$principal=New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$settings=New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 45)
Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Research-only public option snapshot collection; skips closed sessions and duplicate days. No brokerage orders.' | Out-Null
Get-ScheduledTask -TaskName $task | Select-Object TaskName,State

