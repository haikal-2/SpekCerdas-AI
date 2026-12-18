# SpekCerdas AI

**Live Demo (Vercel):** https://spekcerdas-ai.vercel.app

SpekCerdas AI adalah aplikasi web konsultasi gadget (laptop dan smartphone) berbasis arsitektur full-stack dengan FastAPI, React, Data Science tabular (`pandas`), regresi Machine Learning (`scikit-learn`), RAG glosarium hardware (`FAISS` + `PyMuPDF`), serta LangChain Agent dengan Google Gemini (`models/gemini-3.5-flash-lite`).

Aplikasi ini membantu pengguna memilih perangkat sesuai anggaran dan skenario penggunaan, membandingkan dua perangkat secara head-to-head, menaksir harga wajar gadget bekas, serta memahami istilah teknis hardware berdasarkan dokumen PDF lokal.

---

## Arsitektur Full-Stack dan Data Science

SpekCerdas AI memisahkan antarmuka web modern di frontend dari layanan API dan mesin analitik di backend, tetapi tetap bisa dikemas dalam satu container Docker saat produksi (FastAPI melayani endpoint `/api/*` sekaligus berkas statis hasil build Vite di `frontend/dist/`).

```text
[Browser / Pengguna]
        |  HTTP JSON (pesan, riwayat chat, filter aktif)
        v
[Frontend: React 18 + TypeScript + Vite + Tailwind CSS + Framer Motion]
        |  /api/health  |  /api/catalog/summary  |  /api/chat  |  /api/estimate-used
        v
[Backend: FastAPI + Uvicorn + Pydantic v2 (backend/main.py)]
        |
        v
[LangChain Agent (create_agent) + Google Gemini (models/gemini-3.5-flash-lite)]
   |                   |                   |                       |
   v                   v                   v                       v
recommend_gadgets   compare_gadgets   estimate_used_price   search_hardware_glossary
(Pandas Weighted)   (Pandas CSV)      (RandomForest ML)     (FAISS + PDF RAG)
```

Komponen inti sistem:

1. **Frontend (`frontend/`):** React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Lucide React, dan `react-markdown` (`remark-gfm`) untuk filter konteks real-time (anggaran, skenario, kategori), tampilan kartu perangkat, tabel perbandingan Markdown, dan kalkulator valuasi harga bekas.
2. **Backend API (`backend/`):** FastAPI dan Pydantic v2 yang menangani validasi input, orkestrasi agen LangChain, pelacakan telemetri tool per giliran via `ContextVar`, CORS terkonfigurasi, serta penyajian SPA produksi dari `frontend/dist/`.
3. **Orkestrasi Agen AI (`backend/agent.py` & `backend/tools.py`):** LangChain `create_agent` memakai `ChatGoogleGenerativeAI` dengan model utama `models/gemini-3.5-flash-lite` (fallback `models/gemini-3.1-flash-lite`) dan 4 tool function calling deterministik.
4. **Rekomendasi & Perbandingan Tabular (`core/retriever.py`, `core/recommender.py`):** Mengolah `data/processed/gadgets_clean.csv` berisi **62 perangkat** (`36` laptop dan `26` smartphone dari `12` merek, rilis `2022` sampai `2025`, rentang harga `Rp 2.399.000` sampai `Rp 31.999.000`) menggunakan skoring berbobot per skenario (`Kuliah/Kantor`, `Desain/Editing`, `Konten Kreator`, `Gaming`), stratifikasi kategori, dan diversifikasi merek.
5. **Estimasi Harga Bekas ML (`models/used_price_model.joblib`):** Pipeline `ColumnTransformer` (`OneHotEncoder` + fitur numerik) dan `RandomForestRegressor` (`n_estimators=200`) yang dilatih pada `296` data harga bekas (`data/processed/used_gadgets_clean.csv`) untuk memprediksi harga tengah serta batas wajar +/- 10%.
6. **RAG Glosarium Hardware (`vectorstore/faiss_hardware_db/`):** Indeks vektor lokal FAISS dari `data/docs/panduan_hardware.pdf` (`6` halaman, `14` potongan teks) menggunakan `models/gemini-embedding-001` untuk menjelaskan TDP, arsitektur CPU/GPU, panel IPS vs OLED/AMOLED, RAM DDR4/DDR5/LPDDR5, SSD SATA vs NVMe, dan kesehatan baterai.

---

## 4 Tool Function Calling dan Endpoint REST API

### Tool Function Calling (LangChain Agent)

| Nama Tool | Sumber Data | Fungsi Utama |
| :--- | :--- | :--- |
| `recommend_gadgets` | `data/processed/gadgets_clean.csv` | Menyaring dan memberi skor rekomendasi laptop/smartphone sesuai anggaran, skenario, dan kategori. |
| `compare_gadgets` | `data/processed/gadgets_clean.csv` | Membandingkan dua perangkat dari katalog secara head-to-head pada CPU, GPU, RAM/storage, layar, baterai, bobot, TDP, dan harga. |
| `estimate_used_price` | `models/used_price_model.joblib` | Memprediksi harga pasar wajar gadget bekas, rentang +/- 10%, dan status tawaran (`Di Bawah Pasar`, `Harga Wajar`, `Kemahalan`). |
| `search_hardware_glossary` | `vectorstore/faiss_hardware_db/` | Mencari konteks semantik pada `panduan_hardware.pdf` untuk menjawab istilah teknis hardware. |

### Endpoint REST API (`backend/main.py`)

| Method & Path | Deskripsi |
| :--- | :--- |
| `GET /api/health` | Status kesehatan backend, ringkasan katalog (62 unit), kesiapan model ML + metrik held-out, indeks FAISS, dan PDF. |
| `GET /api/catalog/summary` | Menghitung jumlah perangkat yang cocok terhadap filter `budget`, `scenario`, dan `category` secara real-time. |
| `POST /api/chat` | Menjalankan satu giliran percakapan dengan LangChain Agent beserta riwayat chat dan filter konteks aktif. |
| `POST /api/estimate-used` | Menghitung valuasi harga bekas langsung dari form kalkulator beserta analisis singkat dari LLM. |

---

## Ringkasan Evaluasi Rubrik dan Model ML

Pengujian live dijalankan menggunakan `tests/evaluate_rubric.py` langsung terhadap FastAPI `backend/main.py` (`TestClient`).

### Kepatuhan Rubrik Percakapan (6 Kategori)

- **Hasil Total:** **12/12 PASS (100.0%)**, 0 PARTIAL, 0 FAIL pada 16 giliran percakapan live.
- **Latensi Respons:** 1.31 detik sampai 4.37 detik per giliran (rata-rata **2.76 detik**).
- **Cakupan 6 Kategori (masing-masing 2/2 PASS):**
  1. Basic Information Query
  2. Contextual Question
  3. Multi-turn Conversation
  4. Ambiguous Question
  5. Out-of-Domain Question
  6. Knowledge Limitation

### Evaluasi Model Regresi Harga Bekas (Held-Out 80:20)

Model `RandomForestRegressor` di `models/used_price_model.joblib` dievaluasi pada pembagian 80:20 (`236` data latih, `60` data uji, `random_state=42`):

| Metrik | Nilai Terukur |
| :--- | :---: |
| $R^2$ (Koefisien Determinasi) | `0.9899` |
| MAE (Mean Absolute Error) | `Rp 295.389` |
| RMSE (Root Mean Squared Error) | `Rp 399.864` |
| MAPE (Mean Absolute Percentage Error) | `4.27%` |
| Median Absolute Error | `Rp 231.023` |

Laporan evaluasi lengkap beserta transkrip uji live tersedia di [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

---

## Struktur Direktori

```text
SpekCerdasAI/
├── backend/
│   ├── main.py                     # FastAPI app, REST API, CORS, static SPA server
│   ├── agent.py                    # LangChain Agent, Gemini LLM, guardrails, analisis ML
│   ├── tools.py                    # 4 tool function calling + utilitas valuasi
│   └── schemas.py                  # Skema request/response Pydantic v2
├── core/                           # Retriever katalog, skoring rekomendasi, ML, RAG, config
├── frontend/
│   ├── src/                        # Kode sumber React + TypeScript + Tailwind + Framer Motion
│   ├── package.json                # Dependensi & skrip npm (dev, build, preview)
│   └── vite.config.ts              # Konfigurasi Vite + proxy /api ke :8000
├── data/
│   ├── processed/                  # gadgets_clean.csv (62 unit) & used_gadgets_clean.csv (296 baris)
│   └── docs/                       # panduan_hardware.pdf (6 halaman)
├── models/
│   └── used_price_model.joblib     # Pipeline RandomForestRegressor terlatih
├── vectorstore/
│   └── faiss_hardware_db/          # Indeks FAISS (index.faiss & index.pkl)
├── notebooks/                      # 3 notebook CRISP-DM (EDA/cleaning, training ML, build FAISS)
├── docs/
│   └── EVALUATION_REPORT.md        # Laporan evaluasi rubrik live & metrik ML
├── tests/
│   ├── evaluate_rubric.py          # Skrip evaluasi rubrik 12 kasus live
│   └── test_super_app.py           # Suite pengujian pytest
├── Dockerfile                      # Multi-stage single-container build (Node 22 + Python 3.12)
├── .dockerignore                   # Pengecualian berkas build context Docker
├── start_dev.ps1                   # Launcher Windows PowerShell (dev & -Prod)
├── start_dev.sh                    # Launcher Bash macOS/Linux (dev & --prod)
├── requirements.txt                # Dependensi Python backend & Data Science
├── .env.example                    # Template variabel environment (tanpa secret)
└── .gitignore                      # Pengecualian .env, venv, node_modules, dist, cache
```

---

## Daftar Dependensi Utama

### Backend & Data Science (`requirements.txt`)
- **API & Validasi:** `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`, `python-dotenv`
- **LLM & RAG:** `langchain`, `langchain-core`, `langchain-community`, `langchain-google-genai`, `faiss-cpu`, `pymupdf`
- **Data Science & ML:** `pandas`, `scikit-learn`, `joblib`

### Frontend (`frontend/package.json`)
- **UI & Build:** `react` 18, `react-dom` 18, `typescript`, `vite`, `tailwindcss`, `postcss`, `autoprefixer`
- **Interaksi & Konten:** `framer-motion`, `lucide-react`, `react-markdown`, `remark-gfm`

---

## Cara Menjalankan di Lokal

### Prasyarat
- Python `3.11` atau `3.12`
- Node.js `20+` (disarankan `22 LTS`) dan `npm`
- Google Gemini API Key (dibuat dari Google AI Studio)

### 1. Siapkan Environment Python dan `.env`

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Buka `.env` dan isi nilai `GEMINI_API_KEY` dengan API key milik Anda (jangan pernah commit `.env` ke Git):

```env
GEMINI_API_KEY=your_gemini_api_key_here
PORT=7860
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

### 2. Menjalankan dengan Skrip Launcher (Disarankan)

**Windows (PowerShell):**
```powershell
# Mode development (FastAPI :8000 + Vite :5173)
.\start_dev.ps1

# Mode produksi single-service (build frontend + FastAPI :7860)
.\start_dev.ps1 -Prod
```

**macOS / Linux:**
```bash
chmod +x start_dev.sh

# Mode development (FastAPI :8000 + Vite :5173)
./start_dev.sh

# Mode produksi single-service (build frontend + FastAPI :7860)
./start_dev.sh --prod
```

### 3. Menjalankan Secara Manual

**Mode Development (2 terminal terpisah):**
```bash
# Terminal 1: Backend FastAPI di port 8000
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Frontend Vite di port 5173 (proxy /api -> :8000)
cd frontend
npm ci
npm run dev
```

Buka `http://localhost:5173` di browser.

**Mode Produksi Single-Service (1 proses di port 7860):**
```bash
cd frontend
npm ci
npm run build
cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 7860
```

Buka `http://127.0.0.1:7860` di browser.

### 4. Menjalankan Pengujian

```bash
# Uji unit & integrasi non-live
pytest -v tests/test_super_app.py -k "not test_live_llm_four_pillars"

# Evaluasi rubrik live (membutuhkan GEMINI_API_KEY aktif di .env)
python tests/evaluate_rubric.py
```

---

## Panduan Deploy Single-Container (Docker)

File `Dockerfile` memakai build multi-stage (`node:22-alpine` untuk build frontend + `python:3.12-slim` untuk runtime FastAPI), berjalan sebagai user non-root `appuser` (UID `1000`), mengekspos port default `7860`, dan dilengkapi `HEALTHCHECK` ke `/api/health`.

### Uji Container di Lokal

```bash
docker build -t spekcerdas-ai .
docker run --rm -p 7860:7860 --env-file .env spekcerdas-ai
```

Setelah container siap, cek `http://127.0.0.1:7860/api/health` atau buka langsung `http://127.0.0.1:7860`.

### Deploy ke Hugging Face Spaces (Docker)

1. Pastikan folder `data/processed/`, `data/docs/`, `models/`, `vectorstore/`, `backend/`, `core/`, `frontend/`, `requirements.txt`, `Dockerfile`, dan `.dockerignore` sudah ter-commit ke repositori, sementara `.env` tetap diabaikan oleh `.gitignore`.
2. Buat Space baru di [huggingface.co/new-space](https://huggingface.co/new-space), pilih **Space SDK: Docker** (template Blank).
3. Push repositori proyek ke remote Space (atau hubungkan via GitHub Actions).
4. Buka tab **Settings -> Variables and secrets** pada Space, lalu tambahkan **New secret**:
   - Name: `GEMINI_API_KEY`
   - Value: API key Google Gemini Anda
5. Hugging Face Spaces otomatis memetakan trafik ke port `7860` yang sudah didefinisikan pada `Dockerfile` dan menjalankan proses dengan user UID `1000`.

### Deploy ke Render (Docker Web Service)

1. Push repositori ke GitHub (pastikan `.env` tidak ikut ter-commit).
2. Di dashboard [render.com](https://render.com), pilih **New + -> Web Service** dan hubungkan repositori Anda.
3. Pilih **Language / Runtime: Docker** (Render otomatis mendeteksi `Dockerfile` di root repo).
4. Pada bagian **Environment Variables**, tambahkan:
   - `GEMINI_API_KEY` = API key Google Gemini Anda
   - `CORS_ORIGINS` = URL domain publik Render Anda (opsional jika frontend dilayani dari origin yang sama)
5. Atur **Health Check Path** ke `/api/health`. Render otomatis menyuntikkan variabel `PORT`, dan `CMD` pada `Dockerfile` akan menyesuaikan port berdasarkan `${PORT:-7860}`.
6. Klik **Deploy Web Service** dan tunggu proses build selesai.
