# Run ONCE as administrator (right-click PowerShell -> Run as administrator):
#   powershell -ExecutionPolicy Bypass -File C:\Users\user\Desktop\Projects\Avaz\set-gpu-power.ps1
# This PC cuts power when the RTX 4070 SUPER jumps from idle to full clocks (Kernel-Power 41, bugcheck 0: 23 times since
# August, 5 on 2026-10-26; logs\power-*.csv shows each cut at a load step of ~120 W). A lower board power limit trims
# those transients for ~5 % speed. The limit resets at reboot, so a startup task sets it again.
# Undo: Unregister-ScheduledTask AvazGpuPowerLimit -Confirm:$false; nvidia-smi -pl 220
param([int]$Watts = 170)
$smi = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source
& $smi -pl $Watts
$action = New-ScheduledTaskAction -Execute $smi -Argument "-pl $Watts"
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -RunLevel Highest
Register-ScheduledTask -TaskName 'AvazGpuPowerLimit' -Action $action -Trigger $trigger -Principal $principal -Force | Out-Null
"GPU power limit $Watts W now and at every startup (task AvazGpuPowerLimit)."
& $smi --query-gpu=power.limit --format=csv
