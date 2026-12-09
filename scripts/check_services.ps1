# StudyLens-AI service status checker
# ASCII-only on purpose: PowerShell 5.1 reads .ps1 as ANSI (GBK on Chinese
# Windows), so any non-ASCII char here would break parsing.
#
# Can be run directly (prints a status line, exits 0 if all up) or
# dot-sourced by start_all.ps1 to reuse the helper functions.

$ROOT = Split-Path $PSScriptRoot -Parent
$LOCAL_CONFIG = Join-Path $PSScriptRoot ".studylens_local.ps1"
if (Test-Path $LOCAL_CONFIG) { . $LOCAL_CONFIG }
if (-not $PYTHON) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) { $PYTHON = $pythonCmd.Source } else { $PYTHON = "python" }
}

function Test-PortListening {
    param([int]$Port)
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Test-HttpStatus {
    param([string]$Url, [int]$TimeoutSec = 3)
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec $TimeoutSec -ErrorAction Stop
        return [int]$resp.StatusCode
    } catch {
        if ($_.Exception.Response) {
            return [int]$_.Exception.Response.StatusCode.value__
        }
        return 0
    }
}

function Test-Milvus {
    # Real gRPC handshake via the existing client, not just a TCP check.
    if (-not (Test-PortListening 19530)) { return $false }
    if (-not (Test-Path $PYTHON)) { return $false }
    Push-Location $ROOT
    try {
        $code = "import sys; sys.path.insert(0,'src'); from studylens.rag.vector_store import connect_milvus; c=connect_milvus(); c.close(); print('MILVUS_OK')"
        $out = & $PYTHON -c $code 2>$null
        return (($out -join "`n") -match 'MILVUS_OK')
    } finally {
        Pop-Location
    }
}

function Get-ServiceStatus {
    return [ordered]@{
        mysql    = (Test-PortListening 3306)
        tunnel   = (Test-PortListening 19530)
        milvus   = (Test-Milvus)
        backend  = ((Test-HttpStatus 'http://127.0.0.1:8000/health') -eq 200)
        frontend = ((Test-HttpStatus 'http://127.0.0.1:5173') -eq 200)
    }
}

function Show-ServiceStatus {
    $s = Get-ServiceStatus
    $fmt = "MySQL(3306): {0}  |  Tunnel(19530): {1}  |  Milvus gRPC: {2}  |  Backend(8000): {3}  |  Frontend(5173): {4}"
    Write-Host ($fmt -f `
        $(if ($s.mysql) { 'UP' } else { 'DOWN' }), `
        $(if ($s.tunnel) { 'UP' } else { 'DOWN' }), `
        $(if ($s.milvus) { 'OK' } else { 'DOWN' }), `
        $(if ($s.backend) { 'OK' } else { 'DOWN' }), `
        $(if ($s.frontend) { 'OK' } else { 'DOWN' }))
    return $s
}

# Run the report only when executed directly, not when dot-sourced.
if ($MyInvocation.InvocationName -ne '.') {
    $s = Show-ServiceStatus
    $allOk = $s.mysql -and $s.tunnel -and $s.milvus -and $s.backend -and $s.frontend
    if ($allOk) { exit 0 } else { exit 1 }
}
