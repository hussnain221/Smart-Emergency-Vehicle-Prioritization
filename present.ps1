# Launch demo, SUMO-GUI, and analytics dashboard
# Usage: .\present.ps1  (or .\present.ps1 --skip-demo)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    Write-Error "Virtual environment not found at $PythonExe."
    exit 1
}

& $PythonExe -m scripts.present @args
exit $LASTEXITCODE
