# One-click Windows PowerShell setup for storyboard-to-video-pipeline
$ErrorActionPreference = 'Stop'

Write-Host "=== Storyboard-to-Video Pipeline Setup (Windows) ===" -ForegroundColor Cyan

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Error "Python 3.10+ not found on PATH. Install Python from https://www.python.org/downloads/ first."
}

if (-not (Test-Path ".venv")) {
    Write-Host "[1/3] Creating virtual environment (.venv)..."
    python -m venv .venv
}

Write-Host "[2/3] Installing package and dependencies..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Write-Host "[3/3] Running environment check (s2v doctor)..."
& .\.venv\Scripts\s2v.exe doctor

Write-Host ""
Write-Host "Setup complete! Next steps:" -ForegroundColor Green
Write-Host "  1) Activate venv : .\.venv\Scripts\Activate.ps1"
Write-Host "  2) Run quick demo: s2v demo"
Write-Host "  3) Start project : s2v init my_video"
