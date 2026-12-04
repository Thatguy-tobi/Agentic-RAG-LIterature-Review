# Launches the Agentic RAG stack on Windows.
# Usage:  right-click > Run with PowerShell, or:  .\start_app.ps1
# Prereqs you start yourself: Docker Desktop (for GROBID) and Ollama.

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
  Write-Host "[x] venv not found at $python  - create it: py -3.11 -m venv .venv; pip install -r requirements.txt" -ForegroundColor Red
  exit 1
}

function Test-Service($url, $name) {
  try {
    Invoke-WebRequest -Uri $url -TimeoutSec 3 -UseBasicParsing | Out-Null
    Write-Host "[ok]  $name reachable" -ForegroundColor Green
  } catch {
    Write-Host "[!]   $name NOT reachable at $url - start it before answering/ingesting" -ForegroundColor Yellow
  }
}

Write-Host "`nPre-flight checks:" -ForegroundColor Cyan
Test-Service "http://127.0.0.1:11434"        "Ollama   (ollama serve)"
Test-Service "http://127.0.0.1:8070"         "GROBID   (docker run -p 8070:8070 lfoppiano/grobid:0.8.0)"

Write-Host "`nLaunching backend (FastAPI :8000) and frontend (Flask :8001) in new windows..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command",
  "Set-Location '$root'; & '$python' -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000"
)

Start-Process powershell -ArgumentList @(
  "-NoExit", "-Command",
  "Set-Location '$root'; & '$python' src/website/app.py"
)

Write-Host "`nBackend  : http://127.0.0.1:8000/health" -ForegroundColor Green
Write-Host "Frontend : http://127.0.0.1:8001   (login admin / admin123)" -ForegroundColor Green
Write-Host "Close the two new windows to stop the servers.`n"
