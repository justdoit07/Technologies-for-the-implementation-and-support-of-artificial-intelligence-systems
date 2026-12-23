$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { $python = '.venv/Scripts/python.exe' }
else { $python = 'python' }
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
