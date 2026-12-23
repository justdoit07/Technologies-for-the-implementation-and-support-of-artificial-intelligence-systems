$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { $python = '.venv/Scripts/python.exe' }
else { $python = 'python' }
& $python docker_verify.py
exit $LASTEXITCODE
