
# StudyLens-AI Milvus SSH Tunnel

# ECS configuration
$ECS_HOST = "60.205.104.229"
$ECS_USER = "root"

# Port configuration
$LOCAL_PORT = 19530
$REMOTE_PORT = 19530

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
$portCheck = Get-NetTCPConnection `
    -LocalPort $LOCAL_PORT `
    -State Listen `
    -ErrorAction SilentlyContinue

if ($portCheck) {
    Write-Host "ERROR: Local port $LOCAL_PORT is already in use." -ForegroundColor Red
    exit 1
}

Write-Host "Connecting to ECS: $ECS_HOST" -ForegroundColor Green
Write-Host "Local port: $LOCAL_PORT"
Write-Host "Remote port: $REMOTE_PORT"
Write-Host ""
Write-Host "Enter your ECS password when prompted."
Write-Host "Keep this window open while using Milvus."
Write-Host ""

# Start SSH tunnel
& ssh -N `
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" `
    -o ExitOnForwardFailure=yes `
    -o ServerAliveInterval=60 `
    -o ServerAliveCountMax=3 `
    "${ECS_USER}@${ECS_HOST}"

Write-Host ""
Write-Host "SSH tunnel stopped." -ForegroundColor Yellow
