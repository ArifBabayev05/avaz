# Runs GPU jobs only while the GPU is free (the owner also games on this PC). Every 60 s: if other processes hold
# < 4.5 GB of dedicated VRAM (a Hyper-V VM keeps ~2.3 GB) and the job is not running, start it; if a game grabs > 6 GB while the job runs, stop it
# (gen_candidates.py resumes where it left off). Jobs: queue\*.ps1, run in name order, moved to queue\done\ when the
# script exits with "JOB-DONE" in its log.
$root = $PSScriptRoot
New-Item -ItemType Directory -Force "$root\queue\done", "$root\logs" | Out-Null
function Log($m) { Add-Content "$root\logs\gpu-queue.log" ("{0} {1}" -f (Get-Date -Format s), $m) }
function OtherVram([switch]$ExcludeWsl) {
  # "mine" = the running job's whole process tree (uv venv launchers start the real python as a child whose command
  # line does not name the venv) plus any llama-server / Avaz service started outside the queue
  $procs = @(Get-CimInstance Win32_Process)
  # uv's managed CPython and everything under the Avaz folder are only used by this project
  $mine = @($procs | Where-Object { $_.ExecutablePath -match '\\uv\\python\\|\\Projects\\Avaz\\' -or $_.CommandLine -match 'Avaz\\tts-venv|Avaz\\llm-venv|llama-server' } | ForEach-Object { [int]$_.ProcessId })
  # a job that runs inside WSL (wsl.exe ...) holds its VRAM in the WSL VM's process, not in its own process tree;
  # -ExcludeWsl also leaves out the public stack, to ask "would a job fit once the stack is stopped?"
  if ($ExcludeWsl -or ($script:job -and $script:jobIsWsl)) {
    $mine += @($procs | Where-Object { $_.Name -match '^(vmmem|vmmemWSL|vmwp)' } | ForEach-Object { [int]$_.ProcessId })
  }
  if ($script:job) {
    $frontier = @([int]$script:job.Id); $mine += $frontier
    while ($frontier.Count) {
      $kids = @($procs | Where-Object { $frontier -contains [int]$_.ParentProcessId } | ForEach-Object { [int]$_.ProcessId })
      $kids = @($kids | Where-Object { $mine -notcontains $_ }); $mine += $kids; $frontier = $kids
    }
  }
  $sum = 0
  foreach ($s in (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples) {
    $p = [int][regex]::Match($s.InstanceName, 'pid_(\d+)').Groups[1].Value
    if ($mine -notcontains $p) { $sum += $s.CookedValue }
  }
  return [math]::Round($sum / 1GB, 2)
}

# Time-sharing with the public stack in WSL (~/azcall, run_pc.sh): its TTS server keeps ~8 GB of the 12 GB card, and a
# training job next to it spills both into shared memory (a live reply took 12.7 s instead of ~2 s). While a job runs the
# public stack is stopped; when the queue is empty it is started again (run_pc.sh skips services that are already up).
$wsl = "wsl.exe"
function StackUp { try { (Invoke-WebRequest http://127.0.0.1:8000/health -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $false } }
# A caller on the live demo or a Studio job must never lose the stack mid-way: the job waits for a quiet moment.
function StackBusy {
  try {
    $q = ((Invoke-WebRequest http://127.0.0.1:8900/api/status -UseBasicParsing -TimeoutSec 3).Content | ConvertFrom-Json).queue
    return (($q.live_active -gt 0) -or ($null -ne $q.running) -or ($q.queued -gt 0))
  } catch { return $false }
}
function StopStack { Log "stopping public WSL stack for GPU jobs"; & $wsl -d Ubuntu-24.04 -e bash -lc "bash ~/azcall/repo/scripts/pc/run_pc.sh stop" | Out-Null; Start-Sleep 10 }
function StartStack { Log "queue empty: starting public WSL stack"; & $wsl -d Ubuntu-24.04 -e bash -lc "bash ~/azcall/repo/scripts/pc/run_pc.sh" | Out-Null }
$job = $null; $jobName = ""; $jobIsWsl = $false
# A restarted watcher adopts a job that is still running (otherwise it would start a second one next to it).
$running = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match '-File\s+"?[^"]*\\queue\\([^\\"]+)\.ps1' } | Select-Object -First 1
if ($running -and $running.CommandLine -match '\\queue\\([^\\"]+)\.ps1') {
  $job = Get-Process -Id $running.ProcessId -ErrorAction SilentlyContinue; $jobName = $Matches[1]
  if ($job) {
    $jobIsWsl = [bool](Select-String -Path "$root\queue\$jobName.ps1" -Pattern 'wsl\.exe' -Quiet -ErrorAction SilentlyContinue)
    Log "watcher restarted: adopting running job $jobName"
  }
}
# Testers use the public demo in the daytime: "*.night.ps1" jobs (hours of training) only start between 00:00 and 04:00,
# so they are done by the morning.
function Eligible($f) { -not ($f.BaseName -like '*.night') -or (Get-Date).Hour -lt 4 }
while ($true) {
  $other = OtherVram
  if ($job -and $job.HasExited) {
    $log = "$root\logs\$jobName.log"
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern 'JOB-DONE' -Quiet)) {
      Move-Item "$root\queue\$jobName.ps1" "$root\queue\done\" -Force; Log "done: $jobName"
    } else { Log "exited without JOB-DONE: $jobName (will retry)" }
    $job = $null
  }
  if (-not $job) {
    $next = Get-ChildItem "$root\queue\*.ps1" | Sort-Object Name | Where-Object { Eligible $_ } | Select-Object -First 1
    # a game holds the GPU: the job could not start anyway, so the public stack stays up (2026-11-01 it was stopped and
    # stayed down for the whole game)
    if ($next -and (OtherVram -ExcludeWsl) -ge 4.5) { $next = $null }
    if ($next -and (StackUp)) {
      if (StackBusy) { $next = $null } else { StopStack; $other = OtherVram }
    }
    if (-not $next -and -not (StackUp)) { StartStack }
    if ($next -and $other -lt 4.5) {
      $jobName = $next.BaseName
      $jobIsWsl = [bool](Select-String -Path $next.FullName -Pattern 'wsl\.exe' -Quiet)
      $job = Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $next.FullName `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\logs\$jobName.log" -RedirectStandardError "$root\logs\$jobName.err"
      Log "started: $jobName (other VRAM $other GB)"
    }
  } elseif ($other -gt 6) {
    Log "GPU taken by another app ($other GB): stopping $jobName"
    Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $job.Id } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    Stop-Process -Id $job.Id -Force -ErrorAction SilentlyContinue
    $job = $null
  }
  Start-Sleep 60
}

