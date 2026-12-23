param([string]$BaseUrl = 'http://127.0.0.1:8000')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$logDir = Join-Path (Split-Path $PSScriptRoot -Parent) 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
Start-Transcript -Path (Join-Path $logDir 'curl_requests.log') -Force
try {
    foreach ($route in @('health','ready','metadata')) {
        Write-Output "GET /$route"
        & curl.exe -sS -i "$BaseUrl/$route"
        if ($LASTEXITCODE -ne 0) { throw 'curl failed' }
    }
    foreach ($pair in @(@('predict','single'), @('predict/batch','batch'), @('predict','bad'))) {
        Write-Output "POST /$($pair[0]) ($($pair[1]).json)"
        & curl.exe -sS -i -X POST "$BaseUrl/$($pair[0])" -H 'Content-Type: application/json' --data-binary "@examples/$($pair[1]).json"
        if ($LASTEXITCODE -ne 0) { throw 'curl failed' }
    }
} finally { Stop-Transcript }
