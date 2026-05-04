<#
.SYNOPSIS
  排查飞书事件「app not online / httpCode 0 / address 空」等回调不可达问题。

.DESCRIPTION
  检查：本机 Nexus 端口、cloudflared 进程、上次隧道写入的公网 URL 是否可访问。
  不读取 .env 密钥内容；端口从 Python Settings 读取（与 NEXUS_HTTP_LISTEN_PORT 一致）。

  在仓库根目录执行:  powershell -File scripts\feishu_diagnose.ps1
#>
$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

Write-Host "=== Repo ===" -ForegroundColor Cyan
Write-Host $repoRoot

Write-Host "`n=== Nexus listen port (from Settings) ===" -ForegroundColor Cyan
$port = python -c "from core.config import get_settings; get_settings.cache_clear(); print(get_settings().http_listen_port)" 2>$null
if (-not $port -or $port -notmatch '^\d+$') {
    Write-Host "FAIL: could not read http_listen_port (run from repo root, Python env OK?)" -ForegroundColor Red
    exit 1
}
Write-Host "http_listen_port=$port"

Write-Host "`n=== Local GET http://127.0.0.1:$port/health ===" -ForegroundColor Cyan
try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 5
    Write-Host "HTTP $($r.StatusCode)" -ForegroundColor Green
    Write-Host $r.Content
} catch {
    Write-Host "FAIL: Nexus not listening on $port — start: python main.py" -ForegroundColor Red
    Write-Host $_.Exception.Message
}

Write-Host "`n=== Local GET .../webhook/feishu/health ===" -ForegroundColor Cyan
try {
    $r2 = Invoke-WebRequest -Uri "http://127.0.0.1:$port/webhook/feishu/health" -UseBasicParsing -TimeoutSec 5
    Write-Host "HTTP $($r2.StatusCode)" -ForegroundColor Green
    Write-Host $r2.Content
} catch {
    Write-Host "WARN: $($_.Exception.Message)" -ForegroundColor Yellow
}

$httpPush = python -c "from core.config import get_settings; get_settings.cache_clear(); print('true' if get_settings().feishu_http_webhook_enabled else 'false')" 2>$null
Write-Host "`n=== Feishu HTTP push (NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED) ===" -ForegroundColor Cyan
if ($httpPush -eq 'false') {
    Write-Host "OFF (default). Use long-connection + python scripts/feishu_ws_worker.py; remove Request URL in Feishu console or set env to true for HTTP mode." -ForegroundColor Yellow
} elseif ($httpPush -eq 'true') {
    Write-Host "ON — cloudflared / public URL required for Feishu Request URL." -ForegroundColor Green
} else {
    Write-Host "Could not read setting." -ForegroundColor Yellow
}

Write-Host "`n=== cloudflared process ===" -ForegroundColor Cyan
$p = Get-Process -Name "cloudflared" -ErrorAction SilentlyContinue
if ($p) {
    $p | Format-Table Id, Path -AutoSize
} else {
    Write-Host "WARN: no cloudflared process — run scripts\feishu_tunnel.ps1 (tunnel must stay open)" -ForegroundColor Yellow
}

Write-Host "`n=== Public URL (tools\.last_feishu_request_url.txt) ===" -ForegroundColor Cyan
if ($httpPush -ne 'true') {
    Write-Host "SKIP public URL probe (HTTP webhook disabled)." -ForegroundColor Yellow
} elseif (-not (Test-Path (Join-Path $repoRoot "tools\.last_feishu_request_url.txt"))) {
    Write-Host "MISSING: run scripts\feishu_tunnel.ps1 once; it writes the Feishu Request URL here." -ForegroundColor Yellow
} else {
    $urlFile = Join-Path $repoRoot "tools\.last_feishu_request_url.txt"
    $feishuUrl = (Get-Content $urlFile -Raw).Trim()
    Write-Host "Saved: $feishuUrl"
    if ($feishuUrl -match '^https://') {
        $base = $feishuUrl -replace '/webhook/feishu/?$', ''
        $probe = "$base/webhook/feishu/health"
        Write-Host "Probing: $probe"
        try {
            $rp = Invoke-WebRequest -Uri $probe -UseBasicParsing -TimeoutSec 15
            Write-Host "HTTP $($rp.StatusCode)" -ForegroundColor Green
            Write-Host $rp.Content
        } catch {
            Write-Host "FAIL: public URL not reachable (tunnel down or DNS). Feishu will show app not online." -ForegroundColor Red
            Write-Host $_.Exception.Message
        }
    }
}

Write-Host "`n=== Feishu long-connection (optional) ===" -ForegroundColor Cyan
$cred = python -c @"
from core.config import get_settings
get_settings.cache_clear()
s = get_settings()
aid = (s.feishu_app_id or '').strip()
sec = (s.feishu_app_secret.get_secret_value() if s.feishu_app_secret else '') or ''
print('app_id_configured=' + str(bool(aid)))
print('app_secret_configured=' + str(bool(sec.strip())))
"@ 2>$null
if ($cred) { Write-Host $cred } else { Write-Host "WARN: could not load Settings" -ForegroundColor Yellow }
Write-Host "Long-connection: run python scripts/feishu_ws_worker.py (or scripts\feishu_ws_start.ps1) together with python main.py."
Write-Host "Tunnel / cloudflared is not required for receiving events via long-connection."

Write-Host "`n=== Feishu HTTP push checklist (only if NEXUS_FEISHU_HTTP_WEBHOOK_ENABLED=true) ===" -ForegroundColor Cyan
Write-Host '1. Request URL = https://....trycloudflare.com/webhook/feishu — Save in Feishu console.'
Write-Host '2. Restarting cloudflared changes hostname; update console every time.'
Write-Host '3. Keep python main.py and cloudflared running; do not sleep the PC.'
Write-Host '4. Default is long-connection: leave Request URL empty in Feishu or expect HTTP probe failures.'
