# Sudden power cuts (Kernel-Power 41, bugcheck 0) hit this PC under GPU jobs: logs GPU temperature/power/clock/util and
# CPU load every 2 s so the last lines before the next cut show what the machine was doing. One file per day; each line
# is appended and closed at once (survives a power cut up to the OS write cache).
$root = $PSScriptRoot
while ($true) {
  $g = (& nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,fan.speed --format=csv,noheader,nounits) -replace '\s', ''
  $c = (Get-Counter '\Processor(_Total)\% Processor Time', '\Processor Information(_Total)\% Processor Performance' -ErrorAction SilentlyContinue).CounterSamples
  $cpu = if ($c) { '{0:N0},{1:N0}' -f $c[0].CookedValue, $c[1].CookedValue } else { ',' }
  [IO.File]::AppendAllText("$root\logs\power-$(Get-Date -Format yyyyMMdd).csv", "$(Get-Date -Format HH:mm:ss),$g,$cpu`r`n")
  Start-Sleep 2
}
