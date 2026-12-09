# StudyLens-AI local dev launcher (Windows PowerShell 5.1)
#
# Orchestrates: MySQL check -> Milvus SSH tunnel -> FastAPI -> Vite frontend.
# Reuses scripts/check_services.ps1 (helpers) and scripts/start_milvus_tunnel.ps1.
# Already-running services are skipped. A port occupied by another process is
# reported but never killed. FastAPI starts WITHOUT --reload.
#
# IMPORTANT: keep this file ASCII-only. PowerShell 5.1 reads .ps1 as ANSI
# (GBK on Chinese Windows); any non-ASCII char breaks parsing.

$ErrorActionPreference = "Stop"

# Auto-locate project root from this script's location (scripts/ -> parent).
$ROOT = Split-Path $PSScriptRoot -Parent
$LOCAL_CONFIG = Join-Path $PSScriptRoot ".studylens_local.ps1"
if (Test-Path $LOCAL_CONFIG) { . $LOCAL_CONFIG }
if (-not $PYTHON) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) { $PYTHON = $pythonCmd.Source } else { $PYTHON = "python" }
}
$CHECK = Join-Path $PSScriptRoot "check_services.ps1"
$TUNNEL = Join-Path $PSScriptRoot "start_milvus_tunnel.ps1"

# Load reusable helpers (Test-PortListening, Test-HttpStatus, Test-Milvus,
# Get-ServiceStatus, Show-ServiceStatus). Dot-source does not run their report.
. $CHECK

function Wait-For {
    param(
        [scriptblock]$Condition,
        [int]$TimeoutSec = 120,
        [int]$IntervalSec = 2
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (& $Condition) { return $true }
        Start-Sleep -Seconds $IntervalSec
    }
    return (& $Condition)
}

function Start-NewWindow {
    param([string]$Command)
    Start-Process -FilePath "powershell.exe" -ArgumentList @(
        "-NoExit", "-Command", $Command
    ) | Out-Null
}

function Fail {
    param([string]$Message)
    Write-Host ""
    Write-Host "  ERROR: $Message" -ForegroundColor Red
    Write-Host "  No existing process was killed. Fix the issue and re-run start.bat." -ForegroundColor Yellow
    # When launched via start.bat, the batch file's final 'pause' keeps this
    # window open so the reason stays visible.
    exit 1
}

Write-Host "====================================" -ForegroundColor Cyan
Write-Host " StudyLens-AI start" -ForegroundColor Cyan
Write-Host "====================================" -ForegroundColor Cyan
Write-Host "Root: $ROOT"
Write-Host "Python: $PYTHON"

# ------------------------------------------------------------------
# 1. MySQL 3306 (check only; do not start it)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[1/4] MySQL 3306 ..." -ForegroundColor Cyan
if (Test-PortListening 3306) {
    Write-Host "  MySQL 3306 listening, OK" -ForegroundColor Green
} else {
    Fail "MySQL is not listening on 3306. Start the local MySQL service first."
}

# ------------------------------------------------------------------
# 2. Milvus SSH tunnel 19530 + gRPC handshake
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[2/4] Milvus tunnel 19530 ..." -ForegroundColor Cyan
if (Test-Milvus) {
    Write-Host "  Milvus tunnel up and gRPC handshake OK, skip" -ForegroundColor Green
} elseif (Test-PortListening 19530) {
    Write-Host "  Port 19530 in use but gRPC handshake failed; waiting for tunnel..." -ForegroundColor Yellow
    if (-not (Wait-For { Test-Milvus } 60 3)) {
        Fail "Port 19530 is occupied but Milvus is not reachable. Check the occupying process."
    }
    Write-Host "  Milvus ready" -ForegroundColor Green
} else {
    Write-Host "  Starting Milvus SSH tunnel in a new window." -ForegroundColor Green
    Write-Host "  Enter your ECS SSH password when prompted in that window." -ForegroundColor Yellow
    Start-NewWindow "Set-Location '$ROOT'; Write-Host 'StudyLens-AI Milvus Tunnel :19530' -ForegroundColor Cyan; & '$TUNNEL'"
    if (-not (Wait-For { Test-Milvus } 120 3)) {
        Fail "Milvus tunnel did not become ready in 120s. Check the tunnel window (password / network)."
    }
    Write-Host "  Milvus ready" -ForegroundColor Green
}

# ------------------------------------------------------------------
# 3. FastAPI 8000 (no --reload)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[3/4] FastAPI 8000 ..." -ForegroundColor Cyan
$beHealth = { (Test-HttpStatus 'http://127.0.0.1:8000/health') -eq 200 }
if (& $beHealth) {
    Write-Host "  Backend /health OK, skip" -ForegroundColor Green
} elseif (Test-PortListening 8000) {
    Write-Host "  Port 8000 in use; waiting for /health (will not kill any process)..." -ForegroundColor Yellow
    if (-not (Wait-For $beHealth 40 2)) {
        Fail "Port 8000 is occupied but /health is not OK. Check the occupying process."
    }
    Write-Host "  Backend /health OK (already running)" -ForegroundColor Green
} else {
    Write-Host "  Starting backend (uvicorn, no --reload)..." -ForegroundColor Green
    $beCmd = "Set-Location '$ROOT'; Write-Host 'StudyLens-AI Backend :8000' -ForegroundColor Cyan; & '$PYTHON' -m uvicorn studylens.main:app --app-dir src --host 127.0.0.1 --port 8000"
    Start-NewWindow $beCmd
    if (-not (Wait-For $beHealth 90 2)) {
        Fail "Backend /health not ready in 90s. Check the backend window for errors."
    }
    Write-Host "  Backend /health OK" -ForegroundColor Green
}

# ------------------------------------------------------------------
# 4. Frontend 5173 (Vite)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[4/4] Frontend 5173 ..." -ForegroundColor Cyan
$feOk = { (Test-HttpStatus 'http://127.0.0.1:5173') -eq 200 }
if (& $feOk) {
    Write-Host "  Frontend OK, skip" -ForegroundColor Green
} elseif (Test-PortListening 5173) {
    Write-Host "  Port 5173 in use; waiting for HTTP (will not kill any process)..." -ForegroundColor Yellow
    if (-not (Wait-For $feOk 40 2)) {
        Fail "Port 5173 is occupied but is not serving HTTP. Check the occupying process."
    }
    Write-Host "  Frontend OK (already running)" -ForegroundColor Green
} else {
    Write-Host "  Starting frontend (vite)..." -ForegroundColor Green
    $feCmd = "Set-Location '$ROOT\frontend'; Write-Host 'StudyLens-AI Frontend :5173' -ForegroundColor Cyan; npm run dev"
    Start-NewWindow $feCmd
    if (-not (Wait-For $feOk 90 2)) {
        Fail "Frontend not ready in 90s. Check the frontend window for errors."
    }
    Write-Host "  Frontend OK" -ForegroundColor Green
}

# ------------------------------------------------------------------
# All ready -> show status and open browser
# ------------------------------------------------------------------
Write-Host ""
Write-Host "All services ready." -ForegroundColor Green
Show-ServiceStatus | Out-Null
Write-Host ""
Write-Host "Opening http://127.0.0.1:5173 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:5173"
Write-Host ""
Write-Host "Close a service's window to stop that service." -ForegroundColor Yellow
Write-Host "After editing .env, restart the backend window." -ForegroundColor Yellow
