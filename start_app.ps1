# Launches the Agentic RAG stack on Windows.
# Usage:  right-click > Run with PowerShell, or:  .\start_app.ps1
# Prereqs you start yourself: Docker Desktop (for GROBID) and Ollama.
#
# Ports and service addresses are read from .env (BACKEND_BASE_URL, FRONTEND_PORT,
# GROBID_URL, OLLAMA_BASE_URL), so the API starts on the port the website calls.

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
  Write-Host "[x] venv not found at $python  - create it: py -3.11 -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt" -ForegroundColor Red
  exit 1
}
& $python -c "import sys" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[x] the venv's Python does not start (it may point to a Python from another computer)." -ForegroundColor Red
  Write-Host "    Repair it with:  py -3.11 -m venv --upgrade .venv" -ForegroundColor Red
  exit 1
}

# Read simple KEY=value lines from .env (values are never printed).
$envFile = @{}
$envPath = Join-Path $root ".env"
if (Test-Path $envPath) {
  foreach ($line in Get-Content $envPath) {
    if ($line -match '^\s*([A-Z0-9_]+)\s*=\s*(.*)$') { $envFile[$Matches[1]] = $Matches[2].Trim().Trim('"') }
  }
}
function Get-Setting($name, $default) { if ($envFile[$name]) { $envFile[$name] } else { $default } }

$backendUrl  = Get-Setting "BACKEND_BASE_URL" "http://127.0.0.1:8000"
$backendPort = ([System.Uri]$backendUrl).Port
$frontPort   = Get-Setting "FRONTEND_PORT" "8001"
$grobidUrl   = Get-Setting "GROBID_URL" "http://127.0.0.1:8070"
$ollamaUrl   = Get-Setting "OLLAMA_BASE_URL" "http://127.0.0.1:11434"

function Test-Service($url, $name) {
  try {
    Invoke-WebRequest -Uri $url -TimeoutSec 3 -UseBasicParsing | Out-Null
    Write-Host "[ok]  $name reachable" -ForegroundColor Green
  } catch {
    Write-Host "[!]   $name NOT reachable at $url - start it before answering/ingesting" -ForegroundColor Yellow
  }
}

Write-Host "`nPre-flight checks:" -ForegroundColor Cyan
Test-Service $ollamaUrl "Ollama   (ollama serve)"
Test-Service $grobidUrl "GROBID   (docker run -p 8070:8070 lfoppiano/grobid:0.8.0)"

Write-Host "`nLaunching API (FastAPI :$backendPort) and website (Flask :$frontPort) in new windows..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command",
  "Set-Location '$root'; & '$python' -m uvicorn src.api.server:app --host 127.0.0.1 --port $backendPort"
)

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command",
  "Set-Location '$root'; & '$python' src/website/app.py"
)

Write-Host "`nAPI      : http://127.0.0.1:$backendPort/health" -ForegroundColor Green
Write-Host "Website  : http://127.0.0.1:$frontPort   (log in with APP_USERNAME / APP_PASSWORD from .env; default admin / admin123)" -ForegroundColor Green
Write-Host "Close the two new windows to stop the servers.`n"
