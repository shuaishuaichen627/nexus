<#
.SYNOPSIS
  Expose local Nexus (FastAPI) via Cloudflare Quick Tunnel for Feishu HTTPS callbacks.

.DESCRIPTION
  1. Start Nexus first (端口与 NEXUS_HTTP_LISTEN_PORT / cloudflared 一致)，例如：
     python main.py   或   python -m uvicorn main:app --host 127.0.0.1 --port 8001
  2. Run this script; when the tunnel is ready it prints one line:
     [Feishu] Request URL: https://....trycloudflare.com/webhook/feishu
  3. Paste that line into Feishu event subscription Request URL.

  Quick Tunnel hostname changes each run unless you use a named Cloudflare tunnel.

.PARAMETER Port
  Local port where Nexus listens (default 8001).
#>
param(
    [int] $Port = 8001
)

if ($env:NEXUS_HTTP_LISTEN_PORT -match '^\d+$') {
    $Port = [int]$env:NEXUS_HTTP_LISTEN_PORT
}

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $repoRoot) { $repoRoot = (Get-Location).Path }

$localExe = Join-Path $repoRoot "tools\cloudflared.exe"
$cf = $null
if (Test-Path $localExe) {
    $cf = $localExe
} else {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { $cf = $cmd.Source }
}

if (-not $cf) {
    Write-Host "cloudflared not found." -ForegroundColor Red
    Write-Host "Either place tools\cloudflared.exe in the repo root, or install:" -ForegroundColor Yellow
    Write-Host "  winget install Cloudflare.cloudflared" -ForegroundColor Yellow
    Write-Host "Then restart this terminal." -ForegroundColor Yellow
    exit 1
}

$url = "http://127.0.0.1:$Port"
Write-Host "Starting Quick Tunnel -> $url" -ForegroundColor Cyan
Write-Host "Watching for trycloudflare.com ... (Feishu URL prints once when ready)" -ForegroundColor DarkGray
Write-Host ""

$printedFeishuUrl = $false
# Merge stderr so INF lines with the public URL are visible and parseable.
& $cf tunnel --url $url 2>&1 | ForEach-Object {
    $line = ($_ | Out-String).Trim()
    if (-not $line) { return }
    Write-Host $line
    if (-not $printedFeishuUrl -and $line -match 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com') {
        $publicBase = $Matches[0].Trim()
        $feishuUrl = "$publicBase/webhook/feishu"
        Write-Host ""
        Write-Host "[Feishu] Request URL (copy entire line):" -ForegroundColor Green
        Write-Host $feishuUrl -ForegroundColor Green
        Write-Host ""
        $outFile = Join-Path $repoRoot "tools\.last_feishu_request_url.txt"
        try {
            [System.IO.File]::WriteAllText($outFile, "$feishuUrl`n")
            Write-Host "Wrote: $outFile" -ForegroundColor DarkGray
        } catch {
            Write-Host "WARN: could not write $outFile : $_" -ForegroundColor Yellow
        }
        $printedFeishuUrl = $true
    }
}
