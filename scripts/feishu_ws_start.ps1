<#
.SYNOPSIS
  在项目根启动飞书事件「长连接」WebSocket 客户端（需已配置 .env 中的 App ID / Secret）。

.DESCRIPTION
  与 HTTP 回调二选一：控制台选「长连接」并保存后，长期运行本脚本；
  另开终端运行 python main.py（或你的部署）以提供 LLM。

  用法（仓库根或任意目录）:
    powershell -File scripts\feishu_ws_start.ps1
#>
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
python scripts/feishu_ws_worker.py
