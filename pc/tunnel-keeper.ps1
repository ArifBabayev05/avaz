# Windows port of scripts/pc/tunnel_keeper.sh: keeps a cloudflared quick tunnel to the Studio backend (127.0.0.1:8900)
# alive and publishes its URL to the azcall-studio Worker (POST /__origin with the shared proxy secret), so
# https://azcall-studio.babayevv-arif05.workers.dev and the landing page always reach this PC while it is on.
# Secret: secrets\proxy-secret.txt (same value as the Worker's PROXY_SECRET). Without it the tunnel still runs
# (direct URL in logs\tunnel-url.txt) but the Worker is not updated.
param([string]$Studio = "https://azcall-studio.babayevv-arif05.workers.dev", [string]$Slot = "primary")
$root = $PSScriptRoot
$cf = "$root\bin\cloudflared.exe"
$secretFile = "$root\secrets\proxy-secret.txt"
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
$tlog = "$root\logs\cloudflared.log"
function Log($m) { Add-Content "$root\logs\tunnel-keeper.log" ("{0} {1}" -f (Get-Date -Format s), $m) }
function Status($u) { try { (Invoke-WebRequest "$u/login" -UseBasicParsing -TimeoutSec 15 -MaximumRedirection 0).StatusCode } catch { 0 } }

$proc = $null; $url = ""
function Start-Tunnel {
  if ($script:proc -and -not $script:proc.HasExited) { $script:proc.Kill() }
  Set-Content $tlog ""
  $script:proc = Start-Process $cf -ArgumentList "tunnel","--no-autoupdate","--url","http://127.0.0.1:8900" `
    -WindowStyle Hidden -RedirectStandardError $tlog -PassThru
  $script:url = ""
  for ($i = 0; $i -lt 60 -and -not $script:url; $i++) {
    Start-Sleep 1
    $m = Select-String -Path $tlog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($m) { $script:url = $m.Matches[0].Value }
  }
  if (-not $script:url) { Log "no tunnel URL after 60 s"; return }
  for ($i = 0; $i -lt 30; $i++) { if ((Status $script:url) -eq 200) { break }; Start-Sleep 3 }
  Set-Content "$root\logs\tunnel-url.txt" $script:url
  if (Test-Path $secretFile) {
    $secret = (Get-Content $secretFile -Raw).Trim()
    try {
      $r = Invoke-WebRequest "$Studio/__origin" -Method Post -UseBasicParsing -TimeoutSec 15 -ContentType "application/json" `
        -Headers @{ "x-azcall-proxy" = $secret } -UserAgent "Mozilla/5.0 AvazPC" -Body (@{ origin = $script:url; slot = $Slot } | ConvertTo-Json)
      Log "tunnel up, origin published ($($r.StatusCode)): $($script:url)"
    } catch { Log "WARNING: publishing the origin failed: $($_.Exception.Message)" }
  } else { Log "tunnel up (not published, no secrets\proxy-secret.txt): $($script:url)" }
}

Start-Tunnel
$fails = 0
while ($true) {
  Start-Sleep 60
  if ($proc -and -not $proc.HasExited -and (Status $url) -eq 200) { $fails = 0; continue }
  $fails++
  if ($fails -ge 2) { Log "tunnel dead, replacing"; Start-Tunnel; $fails = 0 }
}
