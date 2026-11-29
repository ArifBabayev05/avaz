# One-time setup (run by the owner): start the Avaz stack, the public tunnel and the GPU job queue at every Windows
# logon, so the demo stays reachable whenever this PC is on. Remove with: Unregister-ScheduledTask Avaz-* -Confirm:$false
$root = $PSScriptRoot
$ps = "powershell.exe"
$jobs = @{
  "Avaz-Stack"     = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\start-all.ps1`""
  "Avaz-Tunnel"    = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\tunnel-keeper.ps1`""
  "Avaz-GpuQueue"  = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\gpu-queue.ps1`""
}
foreach ($name in $jobs.Keys) {
  $action = New-ScheduledTaskAction -Execute $ps -Argument $jobs[$name] -WorkingDirectory $root
  $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
  $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0 `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 2)
  Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
  "registered $name"
}
"Done. The stack starts at the next logon; to start it now: Start-ScheduledTask Avaz-Stack; Start-ScheduledTask Avaz-Tunnel"
