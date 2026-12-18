param(
    [switch]$Prod,
    [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Resolve-PythonExe {
    $candidates = @(
        (Join-Path $ProjectRoot "venv\Scripts\python.exe"),
        (Join-Path $ProjectRoot ".venv\Scripts\python.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    throw "Python tidak ditemukan. Buat virtual environment terlebih dahulu: python -m venv venv"
}

$PythonExe = Resolve-PythonExe

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Write-Warning "File .env belum ditemukan. Salin .env.example ke .env lalu isi GEMINI_API_KEY."
}

$FrontendDir = Join-Path $ProjectRoot "frontend"
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[SpekCerdas AI] Menginstal dependensi frontend..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    try {
        npm ci
        if ($LASTEXITCODE -ne 0) {
            npm install
        }
    } finally {
        Pop-Location
    }
}

if ($Prod) {
    Write-Host "[SpekCerdas AI] Mode produksi single-service: membangun frontend..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) {
            throw "Build frontend gagal."
        }
    } finally {
        Pop-Location
    }

    Write-Host "[SpekCerdas AI] Menjalankan FastAPI + SPA di http://127.0.0.1:$Port" -ForegroundColor Green
    & $PythonExe -m uvicorn backend.main:app --host 0.0.0.0 --port $Port
    exit $LASTEXITCODE
}

Write-Host "[SpekCerdas AI] Mode development:" -ForegroundColor Green
Write-Host "  Backend API : http://127.0.0.1:8000" -ForegroundColor Cyan
Write-Host "  Frontend UI : http://localhost:5173" -ForegroundColor Cyan
Write-Host "Tekan Ctrl+C untuk menghentikan kedua server." -ForegroundColor Yellow

$BackendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $ProjectRoot `
    -NoNewWindow `
    -PassThru

try {
    Push-Location $FrontendDir
    try {
        npm run dev
    } finally {
        Pop-Location
    }
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Write-Host "`n[SpekCerdas AI] Menghentikan backend server (PID $($BackendProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
