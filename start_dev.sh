#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PROD_MODE=false
PORT="${PORT:-7860}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prod)
      PROD_MODE=true
      shift
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Argumen tidak dikenal: $1"
      echo "Penggunaan: ./start_dev.sh [--prod] [--port 7860]"
      exit 1
      ;;
  esac
done

if [[ -x "$PROJECT_ROOT/venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/venv/bin/python"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "Python 3 tidak ditemukan. Buat virtual environment terlebih dahulu: python3 -m venv venv"
  exit 1
fi

if [[ ! -f "$PROJECT_ROOT/.env" ]]; then
  echo "[Peringatan] File .env belum ditemukan. Salin .env.example ke .env lalu isi GEMINI_API_KEY."
fi

FRONTEND_DIR="$PROJECT_ROOT/frontend"
if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "[SpekCerdas AI] Menginstal dependensi frontend..."
  (cd "$FRONTEND_DIR" && (npm ci || npm install))
fi

if [[ "$PROD_MODE" == true ]]; then
  echo "[SpekCerdas AI] Mode produksi single-service: membangun frontend..."
  (cd "$FRONTEND_DIR" && npm run build)
  echo "[SpekCerdas AI] Menjalankan FastAPI + SPA di http://127.0.0.1:${PORT}"
  exec "$PYTHON_BIN" -m uvicorn backend.main:app --host 0.0.0.0 --port "$PORT"
fi

echo "[SpekCerdas AI] Mode development:"
echo "  Backend API : http://127.0.0.1:8000"
echo "  Frontend UI : http://localhost:5173"
echo "Tekan Ctrl+C untuk menghentikan kedua server."

"$PYTHON_BIN" -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

cleanup() {
  if kill -0 "$BACKEND_PID" >/dev/null 2>&1; then
    echo ""
    echo "[SpekCerdas AI] Menghentikan backend server (PID $BACKEND_PID)..."
    kill "$BACKEND_PID" >/dev/null 2>&1 || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

(cd "$FRONTEND_DIR" && npm run dev)
