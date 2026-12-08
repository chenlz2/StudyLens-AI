
# StudyLens-AI Milvus SSH Tunnel
#
# Server host/user are NOT stored in Git. Provide them in one of two ways:
#   1) Environment variables (current session):
#        $env:MILVUS_TUNNEL_HOST = "your.server.example.com"
#        $env:MILVUS_TUNNEL_USER = "your_user"
#   2) Local config file (recommended for double-click start.bat), gitignored:
#        scripts/.milvus_tunnel.local.ps1
#      content:
#        $MILVUS_TUNNEL_HOST = "your.server.example.com"
#        $MILVUS_TUNNEL_USER = "your_user"
#
# The password is never stored: ssh prompts for it in this window.

# Optional local config (gitignored)
$localConfig = Join-Path $PSScriptRoot ".milvus_tunnel.local.ps1"
if (Test-Path $localConfig) {
    . $localConfig
}

# Environment variables take precedence over the local config file
$ECS_HOST = $env:MILVUS_TUNNEL_HOST
if (-not $ECS_HOST) { $ECS_HOST = $MILVUS_TUNNEL_HOST }

$ECS_USER = $env:MILVUS_TUNNEL_USER
if (-not $ECS_USER) { $ECS_USER = $MILVUS_TUNNEL_USER }

# Port configuration
$LOCAL_PORT = 19530
$REMOTE_PORT = 19530

if (-not $ECS_HOST -or -not $ECS_USER) {
    Write-Host "ERROR: tunnel host/user not configured." -ForegroundColor Red
    Write-Host "Set env MILVUS_TUNNEL_HOST / MILVUS_TUNNEL_USER," -ForegroundColor Yellow
    Write-Host "or create $localConfig (gitignored) with:" -ForegroundColor Yellow
    Write-Host '  $MILVUS_TUNNEL_HOST = "your.server.example.com"' -ForegroundColor Yellow
    Write-Host '  $MILVUS_TUNNEL_USER = "your_user"' -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host "====================================" -ForegroundColor Cyan
Write-Host " StudyLens-AI Milvus Tunnel" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan

# Check SSH availability
if (-not (Get-Command ssh -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: SSH command not found." -ForegroundColor Red
    exit 1
}

# Check local port
# Single-line form avoids line-continuation issues in some IDE linters
$portCheck = Get-NetTCPConnection -LocalPort $LOCAL_PORT -State Listen -ErrorAction SilentlyContinue

if ($portCheck) {
    Write-Host "ERROR: Local port $LOCAL_PORT is already in use." -ForegroundColor Red
    exit 1
}

Write-Host "Connecting to host: $ECS_HOST" -ForegroundColor Green
Write-Host "Local port: $LOCAL_PORT"
Write-Host "Remote port: $REMOTE_PORT"
Write-Host ""
Write-Host "Enter your SSH password when prompted."
Write-Host "Keep this window open while using Milvus."
Write-Host ""

# Start SSH tunnel
# Arguments are kept in an array and joined with -f to avoid ${...} interpolation warnings
$sshArgs = @(
    "-N",
    "-L", ("127.0.0.1:{0}:127.0.0.1:{1}" -f $LOCAL_PORT, $REMOTE_PORT),
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=60",
    "-o", "ServerAliveCountMax=3",
    ($ECS_USER + "@" + $ECS_HOST)
)

& ssh @sshArgs

Write-Host ""
Write-Host "SSH tunnel stopped." -ForegroundColor Yellow
