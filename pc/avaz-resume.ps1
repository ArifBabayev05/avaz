# Runs at Windows logon (Startup folder: Avaz-resume.cmd) so work survives the PC's sudden power cuts: starts the GPU
# job queue and the owner's voice-recording page if they are not already running. The public WSL stack has its own
# task ("AzCall GPU server"); the queue stops/starts it around GPU jobs. Remove: delete Avaz-resume.cmd from shell:startup.
$root = $PSScriptRoot
# Started twice at logon (Startup folder + the "Avaz resume" scheduled task, which still runs when a cleaner app disables
# the Startup entry): the second copy exits, so the queue is never started twice
$single = New-Object System.Threading.Mutex($false, 'Local\AvazResume')
if (-not $single.WaitOne(0)) { exit }
Start-Sleep 60  # let the WSL stack task come up first
$procs = @(Get-CimInstance Win32_Process)
if (-not ($procs | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match '-File .*gpu-queue\.ps1' })) {
  Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\gpu-queue.ps1`"" -WorkingDirectory $root -WindowStyle Hidden
}
# services are matched by process name too: any other command line can name these files (2026-11-09 a `du *` in the
# project folder did, and the A/B page, LLM fallback and power log were skipped)
if (-not ($procs | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match '-File .*power-log\.ps1' })) {
  Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\power-log.ps1`"" -WindowStyle Hidden
}
if (-not ($procs | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'question_recorder\.py' })) {
  Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\recorder-run.ps1`"" -WindowStyle Hidden
}
# owner's listening hub (blind A/B pages, votes -> eval/ab_votes): http://127.0.0.1:8770/secim.html
if (-not ($procs | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'ab_server\.py' })) {
  Start-Process "$root\tts-venv\Scripts\python.exe" -ArgumentList "`"$root\ab_server.py`"" -WorkingDirectory $root -WindowStyle Hidden
}
# local landing preview (not deployed): http://localhost:5173
if (-not (Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue)) {
  Start-Process cmd.exe -ArgumentList "/c npx --prefix `"$root\project\landing`" vite `"$root\project\landing`" --port 5173" -WorkingDirectory $root -WindowStyle Hidden
}
# local fallback brain (Gemma 4 E4B + QLoRA on the CPU) for the live agent: http://127.0.0.1:8191/v1
if (-not ($procs | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -match '-File .*llm-local\.ps1' })) {
  Start-Process powershell.exe -ArgumentList "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\llm-local.ps1`"" -WindowStyle Hidden
}
# Colab run watcher (WSL: rclone has the Drive token there); it skips runs that are already copied
Start-Process wsl.exe -ArgumentList '-d', 'Ubuntu-24.04', '-e', 'bash', '/mnt/c/Users/user/Desktop/Projects/Avaz/watch_runs.sh' -WindowStyle Hidden
Add-Content "$root\logs\gpu-queue.log" ("{0} avaz-resume: logon after boot {1}" -f (Get-Date -Format s), (Get-CimInstance Win32_OperatingSystem).LastBootUpTime)
