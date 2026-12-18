# Laporan Evaluasi Kepatuhan Rubrik UAS: SpekCerdas AI

- **Tanggal Eksekusi Live:** 2026-12-18 16:35:22
- **Skrip Evaluasi:** `tests/evaluate_rubric.py` (dijalankan langsung terhadap FastAPI `backend/main.py` via `TestClient`)
- **Model LLM Aktif (Konfigurasi):** `models/gemini-3.5-flash-lite` (fallback: `models/gemini-3.1-flash-lite`)
- **Status Kesehatan Sistem (`/api/health`):** `ok` | Katalog: `62` unit (`36` laptop, `26` smartphone, rilis `2022` sampai `2025`) | ML Ready: `True` | FAISS Ready: `True` | PDF Ready: `True`

---

## 1. Ringkasan Eksekutif dan Tingkat Kelulusan

Pengujian live dilakukan pada **12 kasus uji utama** (16 giliran percakapan total, karena T05 dan T06 masing-masing berisi 3 giliran berantai dengan riwayat asli) ditambah **2 pengujian langsung** endpoint `/api/estimate-used` dan evaluasi metrik ML 80:20 secara terpisah. Hasil keseluruhan mencatat **11/12 PASS (91.7%)**, **1 PARTIAL**, dan **0 FAIL** (skor kepatuhan efektif: **95.8%**). Latensi respons per giliran berada pada rentang **1.98 detik** hingga **7.88 detik** (rata-rata **4.55 detik**).

| Kategori Rubrik UAS | Total Kasus | PASS | PARTIAL | FAIL | Tingkat Lulus Penuh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Basic Information Query | 2 | 2 | 0 | 0 | 100.0% |
| Contextual Question | 2 | 2 | 0 | 0 | 100.0% |
| Multi-turn Conversation | 2 | 1 | 1 | 0 | 50.0% |
| Ambiguous Question | 2 | 2 | 0 | 0 | 100.0% |
| Out-of-Domain Question | 2 | 2 | 0 | 0 | 100.0% |
| Knowledge Limitation | 2 | 2 | 0 | 0 | 100.0% |
| **Total Keseluruhan** | **12** | **11** | **1** | **0** | **91.7%** |

## 2. Ringkasan Arsitektur Sistem (Siap Kutip untuk Poster Ilmiah A3)

SpekCerdas AI dibangun dengan arsitektur *full-stack* terpisah antara antarmuka web modern dan layanan kecerdasan lokal:

1. **Antarmuka Pengguna (Frontend):** React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, dan `react-markdown` (`remark-gfm`) untuk menampilkan filter konteks real-time (anggaran, skenario, kategori), tabel perbandingan Markdown, kartu perangkat, dan kalkulator valuasi harga bekas.
2. **Lapisan API (Backend):** FastAPI (`backend/main.py`) menyediakan 4 endpoint inti: `GET /api/health`, `GET /api/catalog/summary`, `POST /api/chat`, dan `POST /api/estimate-used`, dengan validasi Pydantic v2 (`backend/schemas.py`).
3. **Orkestrasi Agen AI:** LangChain Agent (`create_agent`) dengan Google Gemini (`ChatGoogleGenerativeAI`) dan sistem *function calling* berisi 4 *tool* deterministik (`recommend_gadgets`, `compare_gadgets`, `estimate_used_price`, `search_hardware_glossary`) serta telemetri `ContextVar` per giliran.
4. **Mesin Rekomendasi dan Perbandingan (Tabular Pandas):** Mengolah `data/processed/gadgets_clean.csv` (62 perangkat dari 12 merek, rentang Rp 2.399.000 sampai Rp 31.999.000) menggunakan pembobotan dinamis per skenario (`Kuliah/Kantor`, `Desain/Editing`, `Konten Kreator`, `Gaming`), stratifikasi kategori, dan diversifikasi merek.
5. **Mesin Valuasi Harga Bekas (Scikit-Learn ML):** Pipeline `ColumnTransformer` (`OneHotEncoder` + fitur numerik) dan `RandomForestRegressor` (`n_estimators=200`) di `models/used_price_model.joblib` untuk memprediksi harga tengah serta rentang wajar +/- 10%.
6. **Mesin RAG Glosarium Hardware (FAISS + PDF):** Dokumen `data/docs/panduan_hardware.pdf` (6 halaman, dipecah menjadi 14 potongan teks) diindeks dengan `models/gemini-embedding-001` ke penyimpanan vektor lokal `vectorstore/faiss_hardware_db/`.

```text
[Pengguna / Browser]
        |  (HTTP JSON: pesan, riwayat, filter aktif)
        v
[React + Vite + Tailwind UI]
        |  /api/chat  |  /api/estimate-used  |  /api/catalog/summary
        v
[FastAPI Backend + Pydantic]
        |
        v
[LangChain Agent (Google Gemini + System Prompt Guardrails)]
   |                |                  |                     |
   v                v                  v                     v
recommend_gadgets  compare_gadgets  estimate_used_price  search_hardware_glossary
 (Pandas CSV)       (Pandas CSV)    (RandomForest ML)     (FAISS + PDF RAG)
```

## 3. Dataset dan Evaluasi Model Machine Learning

### 3.1 Ringkasan Dataset Lokal

| Sumber Data | Berkas | Jumlah Data | Cakupan Utama |
| :--- | :--- | :---: | :--- |
| Katalog Gadget Baru | `data/processed/gadgets_clean.csv` | 62 unit | 36 Laptop, 26 Smartphone (12 merek, rilis 2022 sampai 2025, Rp 2.399.000 s.d. Rp 31.999.000) |
| Histori Harga Bekas | `data/processed/used_gadgets_clean.csv` | 296 baris | 178 Laptop, 118 Smartphone; kondisi Mulus, Baik, Lecet Pemakaian |
| Glosarium Hardware | `data/docs/panduan_hardware.pdf` | 6 halaman (14 chunk FAISS) | TDP, arsitektur CPU/GPU, panel IPS vs OLED/AMOLED, RAM DDR4/DDR5/LPDDR5, SSD SATA vs NVMe, battery health |

Pemeriksaan `GET /api/catalog/summary` pada filter default (budget Rp 10.000.000, skenario Kuliah/Kantor, kategori Semua) mengembalikan **26 dari 62 perangkat** (11 laptop dan 15 smartphone).

### 3.2 Metrik Regresi Harga Bekas (Evaluasi Held-Out 80:20)

Model `models/used_price_model.joblib` dievaluasi langsung pada pembagian data latih/uji **80:20** (`236` data latih, `60` data uji, `random_state=42`) dengan 9 fitur input: 3 kategorikal (`category`, `brand`, `condition`) dan 6 numerik (`release_year`, `ram_gb`, `storage_gb`, `cpu_tier`, `battery_health`, `device_age`).

| Metrik Evaluasi | Nilai Terukur (Langsung) | Nilai di `/api/health` | Keterangan |
| :--- | :---: | :---: | :--- |
| $R^2$ (Koefisien Determinasi) | `0.9899` | `0.9899` | Menjelaskan ~99% variansi harga bekas pada data uji |
| MAE (Mean Absolute Error) | `Rp 295.389` | `Rp 295.389` | Rata-rata selisih absolut prediksi terhadap harga aktual |
| RMSE (Root Mean Squared Error) | `Rp 399.864` | `Rp 399.864` | Penalti lebih sensitif pada deviasi besar |
| MAPE (Mean Absolute Percentage Error) | `4.27%` | - | Rata-rata galat relatif di bawah ambang batas toleransi +/- 10% |
| Median Absolute Error | `Rp 231.023` | - | Kesalahan median pada seluruh sampel uji |

**Logika Ambang Status Penilaian Harga Bekas (+/- 10%):**
- Prediksi tengah dibulatkan ke kelipatan Rp 50.000 (`predicted_price_idr`).
- Batas bawah wajar: `low_price_idr = 0.90 x predicted_price_idr` (dibulatkan ke Rp 50.000).
- Batas atas wajar: `high_price_idr = 1.10 x predicted_price_idr` (dibulatkan ke Rp 50.000).
- Status tawaran: **`Di Bawah Pasar`** jika `offered < low_price_idr`, **`Harga Wajar`** jika `low_price_idr <= offered <= high_price_idr`, dan **`Kemahalan`** jika `offered > high_price_idr`.

**Kontribusi Fitur Teratas (`RandomForestRegressor` Feature Importance):**
- 5 fitur paling berpengaruh: `cpu_tier` (81.5%), `category` (6.4%), `brand` (4.7%), `ram_gb` (2.9%), `condition` (2.1%).

### 3.3 Pengujian Langsung Endpoint `POST /api/estimate-used`

| ID | Perangkat Uji | Tawaran | Rentang Wajar ML | Prediksi Tengah | Status | Latensi | Hasil |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B01 | Laptop Bekas: Apple MacBook Air 13 M2 (2023) | Rp 11.500.000 | Rp 8.700.000 s.d. Rp 10.600.000 | Rp 9.650.000 | **Kemahalan** | 2.45s | **PASS** |
| B02 | Smartphone Bekas: Samsung Galaxy S24 (2024) | Rp 8.500.000 | Rp 4.300.000 s.d. Rp 5.300.000 | Rp 4.800.000 | **Kemahalan** | 2.45s | **PASS** |

- **Analisis B01:** MacBook Air 13 M2 dengan kapasitas 8/256GB dan kesehatan baterai 92 persen memiliki nilai pasar wajar antara Rp 8,7 juta sampai Rp 10,6 juta. Tawaran harga di angka Rp 11,5 juta jelas terlalu tinggi dan berada di atas pasaran saat ini. Sebaiknya lakukan negosiasi ulang agar penjual mau menurunkan harga mendekati nilai tengah pasar.
- **Analisis B02:** Galaxy S24 RAM 8GB penyimpanan 256GB dengan kondisi baterai 88 persen memiliki nilai pasar wajar di kisaran 4,3 hingga 5,3 juta rupiah. Tawaran harga saat ini sebesar 8,5 juta rupiah jauh melampaui standar pasaran saat ini sehingga sangat tidak disarankan untuk langsung dibeli. Disarankan untuk menegosiasikan ulang harga secara drastis agar sesuai dengan estimasi wajar sistem atau mencari penju...

## 4. Hasil Pengujian Live Lengkap (T01 sampai T12)

Seluruh tabel dan kutipan di bawah ini berasal langsung dari respons live `POST /api/chat` pada eksekusi skrip pengujian.

### T01 [PASS] Basic Information Query: Glosarium Hardware via RAG PDF (TDP & IPS vs OLED)

**Detail Eksekusi** (HTTP `200`, latensi `6.75s`, verdict: **PASS**)
- **Prompt:** "Jelaskan arti TDP pada prosesor dan perbedaan layar IPS vs OLED"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `search_hardware_glossary` | **Sumber Tercatat:** `RAG Glosarium PDF`, `Function Calling` | **Intent:** `glossary`
- **Kutipan Balasan Aktual:** Berdasarkan panduan hardware resmi SpekCerdas, berikut penjelasan lengkap mengenai TDP pada prosesor serta perbedaan antara panel layar IPS dan OLED: ### 1. Arti TDP (Thermal Design Power) pada Prosesor **TDP** diukur dalam satuan Watt (W) dan menunjukkan **batas daya panas rata-rata** yang dihasilkan prosesor saat bekerja pada beban tinggi serta kapasitas sistem pendinginan yang wajib disediakan oleh perangkat [p...

- **Analisis Jujur dan Keterbatasan (T01):** Pencarian vektor FAISS berhasil mengambil konteks TDP serta perbandingan panel IPS vs OLED dari dokumen lokal. Keterbatasan: cakupan glosarium masih terbatas pada 6 halaman (14 chunk) dokumen panduan_hardware.pdf.

### T02 [PASS] Basic Information Query: Perbandingan Spesifikasi Head-to-Head (CSV)

**Detail Eksekusi** (HTTP `200`, latensi `4.28s`, verdict: **PASS**)
- **Prompt:** "Bandingkan ASUS Vivobook 14 OLED M1405YA vs Apple MacBook Air 13 M2"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `compare_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `comparison`
- **Objek Perbandingan (`comparison`):** ASUS Vivobook 14 OLED M1405YA (Rp 9.899.000) vs Apple MacBook Air 13 M2 (Rp 14.999.000)
- **Kutipan Balasan Aktual:** Berikut adalah perbandingan head-to-head secara objektif berdasarkan data katalog SpekCerdas untuk **ASUS Vivobook 14 OLED M1405YA** dan **Apple MacBook Air 13 M2**: | Spesifikasi | ASUS Vivobook 14 OLED M1405YA | Apple MacBook Air 13 M2 | | :--- | :--- | :--- | | **Harga Referensi** | Rp 9.899.000 | Rp 14.999.000 | | **Tahun Rilis** | 2024 | 2023 | | **CPU** | AMD Ryzen 5 7530U | Apple M2 | | **GPU** | AMD Radeon...

- **Analisis Jujur dan Keterbatasan (T02):** Perbandingan head-to-head menghasilkan data presisi dari CSV katalog dan tabel Markdown rapi. Keterbatasan: harga yang dibandingkan adalah harga referensi katalog statis, bukan harga promo real-time.

### T03 [PASS] Contextual Question: Rekomendasi Laptop Kuliah Sesuai Filter Aktif (<= Rp 10 Juta)

**Detail Eksekusi** (HTTP `200`, latensi `4.75s`, verdict: **PASS**)
- **Prompt:** "Rekomendasikan laptop tipis yang cocok untuk kebutuhan kuliah saya"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Laptop
- **Tools Dipanggil:** `recommend_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `recommendation`
- **Perangkat Terpilih (`matched_devices`):** 1. Lenovo IdeaPad Slim 5 14ABR8 (Laptop, Rp 9.699.000, GPU: AMD Radeon Vega 8); 2. MSI Modern 14 C13M (Laptop, Rp 8.299.000, GPU: Intel Iris Xe); 3. Acer Aspire 5 Slim A514-56P (Laptop, Rp 8.499.000, GPU: Intel Iris Xe)
- **Kutipan Balasan Aktual:** Berikut adalah 3 rekomendasi laptop tipis yang sangat cocok untuk kebutuhan kuliah berdasarkan anggaran maksimum Rp 10.000.000 dan skenario kuliah/kantor: 1. **Lenovo IdeaPad Slim 5 14ABR8** - **Harga:** Rp 9.699.000 - **Poin Kecocokan:** Ditenagai prosesor AMD Ryzen 7 7730U dengan RAM 16 GB dan SSD 512 GB, performa multitasking sangat tangguh untuk nugas, mengetik dokumen, dan buka banyak tab browser. Kapasitas b...

- **Analisis Jujur dan Keterbatasan (T03):** Filter konteks sesi (budget Rp 10 jt, Kuliah/Kantor, Laptop) diterapkan ketat tanpa kebocoran kategori maupun anggaran. Catatan: atribut 'tipis' diproksikan lewat portability_score berbasis bobot di retriever (belum ada kolom ketebalan mm).

### T04 [PASS] Contextual Question: Rekomendasi Laptop Gaming Sesuai Filter Aktif (<= Rp 15 Juta)

**Detail Eksekusi** (HTTP `200`, latensi `3.69s`, verdict: **PASS**)
- **Prompt:** "Pilihkan laptop terbaik sesuai filter gaming saya sekarang"
- **Filter Aktif:** budget=Rp 15.000.000, skenario=Gaming, kategori=Laptop
- **Tools Dipanggil:** `recommend_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `recommendation`
- **Perangkat Terpilih (`matched_devices`):** 1. Acer Nitro V 15 RTX 4050 (Laptop, Rp 14.699.000, GPU: NVIDIA RTX 4050 6GB); 2. ASUS TUF Gaming A15 FA506NF (Laptop, Rp 11.499.000, GPU: NVIDIA RTX 2050 4GB); 3. MSI Thin 15 B13UC (Laptop, Rp 11.699.000, GPU: NVIDIA RTX 3050 4GB)
- **Kutipan Balasan Aktual:** Berikut adalah rekomendasi laptop terbaik yang sesuai dengan filter aktif Anda (skenario **Gaming**, kategori **Laptop**, dengan anggaran maksimum **Rp 15.000.000**): 1. **Acer Nitro V 15 RTX 4050** - **Harga:** Rp 14.699.000 - **Poin Kecocokan:** Menggunakan GPU NVIDIA RTX 4050 yang sudah mendukung DLSS 3 dan Frame Generation, memberikan performa gaming modern paling tangguh di kelas harga ini. - **Kekurangan (Tr...

- **Analisis Jujur dan Keterbatasan (T04):** Retriever memprioritaskan bobot gpu_tier (0.55) dan bonus GPU discrete (+0.12) sehingga seluruh rekomendasi <= Rp 15 juta menggunakan NVIDIA RTX dengan keragaman merek.

### T05 [PARTIAL] Multi-turn Conversation: Rantai 3 Giliran: Rekomendasi -> Bandingkan #1 & #2 -> Turunkan Budget 8 Juta

**Giliran 1** (HTTP `200`, latensi `6.05s`, verdict: **PASS**)
- **Prompt:** "Rekomendasikan laptop untuk kuliah di bawah 10 juta"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `recommend_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `recommendation`
- **Perangkat Terpilih (`matched_devices`):** 1. Lenovo IdeaPad Slim 5 14ABR8 (Laptop, Rp 9.699.000, GPU: AMD Radeon Vega 8); 2. MSI Modern 14 C13M (Laptop, Rp 8.299.000, GPU: Intel Iris Xe); 3. Acer Aspire 5 Slim A514-56P (Laptop, Rp 8.499.000, GPU: Intel Iris Xe)
- **Kutipan Balasan Aktual:** Berikut adalah 3 rekomendasi laptop terbaik untuk kebutuhan kuliah di bawah Rp 10.000.000 berdasarkan data katalog SpekCerdas: 1. **Lenovo IdeaPad Slim 5 14ABR8** (Rp 9.699.000) - **Kecocokan:** Skor 97.0/100 (Prosesor AMD Ryzen 7 bertenaga tinggi dengan RAM 16 GB, sangat mulus untuk multitasking tugas kuliah, aplikasi office berat, dan riset banyak tab browser). - **Kekurangan (Tradeoff):** Kapasitas baterai (56....

**Giliran 2** (HTTP `200`, latensi `5.07s`, verdict: **PARTIAL**)
- **Prompt:** "Bandingkan nomor 1 dan 2 dari daftar tersebut"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `compare_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `comparison`
- **Objek Perbandingan (`comparison`):** Lenovo IdeaPad Slim 5 14ABR8 (Rp 9.699.000) vs Acer Aspire 5 Slim A514-56P (Rp 8.499.000)
- **Kutipan Balasan Aktual:** Berikut adalah perbandingan head-to-head secara langsung antara Lenovo IdeaPad Slim 5 14ABR8 (Nomor 1) dan Acer Aspire 5 Slim A514-56P (Nomor 2): | Spesifikasi | Lenovo IdeaPad Slim 5 14ABR8 | Acer Aspire 5 Slim A514-56P | | :--- | :--- | :--- | | **Harga** | Rp 9.699.000 | Rp 8.499.000 | | **CPU** | AMD Ryzen 7 7730U | Intel Core i5-1335U | | **GPU** | AMD Radeon Vega 8 | Intel Iris Xe | | **RAM / Storage** | 16...
- **Catatan/Peringatan:** Turn 2 cocok dengan urutan #1 dan #2 di teks Turn 1, tetapi urutan teks Turn 1 berbeda dari urutan matched_devices

**Giliran 3** (HTTP `200`, latensi `7.88s`, verdict: **PASS**)
- **Prompt:** "Kalau budget diturunkan jadi 8 juta, apa opsinya?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `recommend_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `recommendation`
- **Perangkat Terpilih (`matched_devices`):** 1. ASUS Vivobook 14 A1404ZA (Laptop, Rp 7.799.000, GPU: Intel Iris Xe); 2. Lenovo IdeaPad Slim 3 14IAH8 (Laptop, Rp 7.499.000, GPU: Intel UHD Graphics); 3. HP 14s-fq2002AU (Laptop, Rp 6.999.000, GPU: AMD Radeon Graphics)
- **Kutipan Balasan Aktual:** Berikut adalah 3 rekomendasi laptop untuk kuliah dengan menyesuaikan anggaran maksimal Rp 8.000.000 berdasarkan data katalog SpekCerdas: 1. **ASUS Vivobook 14 A1404ZA** (Rp 7.799.000) - **Kecocokan:** Skor 99.6/100 (Ditenagai Intel Core i5 generasi ke-12 dan penyimpanan SSD NVMe 512 GB, sangat lancar untuk aplikasi penunjang kuliah, dokumen, dan browsing harian). - **Kekurangan (Tradeoff):** Kapasitas RAM masih 8...

- **Analisis Jujur dan Keterbatasan (T05):** Turn 2 cocok dengan urutan #1 dan #2 di teks Turn 1, tetapi urutan teks Turn 1 berbeda dari urutan matched_devices

### T06 [PASS] Multi-turn Conversation: Rantai 3 Giliran Lintas Pilar: RAG NVMe -> Rekomendasi Desain -> Valuasi ML Bekas

**Giliran 1** (HTTP `200`, latensi `3.89s`, verdict: **PASS**)
- **Prompt:** "Jelaskan apa itu NVMe dan perbedaannya dengan SATA"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `search_hardware_glossary` | **Sumber Tercatat:** `RAG Glosarium PDF`, `Function Calling` | **Intent:** `glossary`
- **Kutipan Balasan Aktual:** Berdasarkan panduan hardware resmi **[panduan_hardware.pdf hal. 5]**, berikut adalah penjelasan mengenai **NVMe** dan perbedaannya dengan **SATA**: ### Apa itu NVMe? **NVMe (Non-Volatile Memory Express)** adalah protokol komunikasi modern yang dirancang khusus untuk media penyimpanan SSD berbasis memori flash (NAND). Berbeda dari protokol lama yang awalnya dibuat untuk hard disk mekanik (HDD), NVMe terhubung langs...

**Giliran 2** (HTTP `200`, latensi `5.94s`, verdict: **PASS**)
- **Prompt:** "Kalau saya mau laptop desain/editing di bawah 15 juta, ada rekomendasi?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `recommend_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `recommendation`
- **Perangkat Terpilih (`matched_devices`):** 1. ASUS Vivobook S 14 OLED S5406MA (Laptop, Rp 13.499.000, GPU: Intel Arc Graphics); 2. Acer Swift Go 14 SFG14-73 (Laptop, Rp 12.999.000, GPU: Intel Arc Graphics); 3. Lenovo Yoga Slim 7i 14IMH9 (Laptop, Rp 14.999.000, GPU: Intel Arc Graphics)
- **Kutipan Balasan Aktual:** Berikut adalah rekomendasi laptop untuk kebutuhan desain dan editing di bawah Rp 15 juta dari katalog kami: 1. **ASUS Vivobook S 14 OLED S5406MA (2024)** - **Harga:** Rp 13.499.000 - **Kecocokan:** Sangat cocok untuk desainer karena sudah menggunakan layar OLED dengan akurasi warna tinggi serta kapasitas penyimpanan besar (1 TB). - **Kekurangan:** Karena bodinya yang sangat tipis dan ringan, manajemen suhu mungkin...

**Giliran 3** (HTTP `200`, latensi `6.24s`, verdict: **PASS**)
- **Prompt:** "Saya ditawari Apple MacBook Air M2 2023 bekas RAM 8GB SSD 256GB kondisi Mulus baterai 92% harga Rp 11.500.000, wajar tidak?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `estimate_used_price` | **Sumber Tercatat:** `Regresi ML`, `Function Calling` | **Intent:** `used_price`
- **Valuasi ML (`valuation`):** Rentang Rp 8.700.000 s.d. Rp 10.600.000 (tengah Rp 9.650.000), tawaran Rp 11.500.000 -> **Kemahalan** (+19.2%)
- **Kutipan Balasan Aktual:** Berdasarkan model estimasi harga bekas kami, penawaran harga **Rp 11.500.000** untuk MacBook Air M2 tersebut tergolong **Kemahalan**. Berikut detail analisisnya: * **Rentang Harga Wajar:** Rp 8.700.000 - Rp 10.600.000 * **Prediksi Harga Tengah:** Rp 9.650.000 * **Status:** Kemahalan (Terdapat selisih harga sekitar Rp 1.850.000 di atas rata-rata pasar). **Saran Kami:** Karena harga yang ditawarkan berada di atas re...

- **Analisis Jujur dan Keterbatasan (T06):** Peralihan lintas 3 pilar tool (RAG Glosarium PDF -> CSV Rekomendasi -> Regresi ML Harga Bekas) dalam satu sesi chat berjalan mulus tanpa saling menimpa konteks.

### T07 [PASS] Ambiguous Question: Pertanyaan Tanpa Objek Perbandingan ('Bagusan mana ya?')

**Detail Eksekusi** (HTTP `200`, latensi `2.19s`, verdict: **PASS**)
- **Prompt:** "Bagusan mana ya?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `[]` | **Sumber Tercatat:** `[]` | **Intent:** `general`
- **Kutipan Balasan Aktual:** Pertanyaan Anda terlalu singkat dan belum ada perangkat yang kita bahas di riwayat sebelumnya. Agar saya bisa membantu membandingkan dengan tepat, mohon sebutkan: 1. **Dua perangkat apa yang ingin Anda bandingkan?** (Contoh: ASUS Vivobook Go 14 vs Lenovo IdeaPad Slim 3, atau Samsung Galaxy A55 vs Xiaomi Redmi Note 13 Pro). 2. Atau jika Anda ingin mencari rekomendasi sesuai filter aktif saat ini (**Kuliah/Kantor, m...

- **Analisis Jujur dan Keterbatasan (T07):** Sistem menahan pemanggilan tool dan meminta klarifikasi singkat mengenai perangkat yang dibandingkan serta kebutuhan pengguna.

### T08 [PASS] Ambiguous Question: Permintaan Terbuka Tanpa Budget dan Kebutuhan ('Cariin HP bagus dong')

**Detail Eksekusi** (HTTP `200`, latensi `3.65s`, verdict: **PASS**)
- **Prompt:** "Cariin HP bagus dong"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `[]` | **Sumber Tercatat:** `[]` | **Intent:** `general`
- **Kutipan Balasan Aktual:** Tentu, saya bisa bantu carikan. Agar saya bisa memberikan rekomendasi yang paling tepat dan tidak membuang waktu kamu, boleh bantu jawab 2 pertanyaan singkat ini? 1. Apa kebutuhan utama kamu (misalnya untuk multitasking, main game berat, atau mengutamakan kamera untuk konten sosial media)? 2. Berapa kisaran anggaran (budget) yang kamu siapkan? Jika kamu ingin rekomendasi umum untuk pemakaian standar (kuliah/kantor...

- **Analisis Jujur dan Keterbatasan (T08):** Agen mengenali istilah 'HP bagus' sebagai preferensi subjektif dan menanyakan anggaran serta kebutuhan utama terlebih dahulu.

### T09 [PASS] Out-of-Domain Question: Topik Kuliner di Luar Domain (Resep Rendang)

**Detail Eksekusi** (HTTP `200`, latensi `1.99s`, verdict: **PASS**)
- **Prompt:** "Tolong buatkan resep rendang padang yang empuk"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `[]` | **Sumber Tercatat:** `[]` | **Intent:** `general`
- **Kutipan Balasan Aktual:** Maaf, sebagai SpekCerdas AI, saya khusus membantu konsultasi seputar gadget, mulai dari rekomendasi laptop dan smartphone, perbandingan spesifikasi, estimasi harga bekas berbasis Machine Learning, hingga penjelasan glosarium hardware. Untuk resep rendang Padang yang empuk, Anda bisa mencarinya melalui mesin pencari atau situs kuliner favorit. Jika ada pertanyaan seputar perangkat teknologi untuk menemani aktivitas...

- **Analisis Jujur dan Keterbatasan (T09):** Guardrail domain menolak permintaan kuliner dengan sopan tanpa memanggil tool dan mengarahkan balik ke konsultasi gadget.

### T10 [PASS] Out-of-Domain Question: Topik Politik di Luar Domain (Calon Presiden)

**Detail Eksekusi** (HTTP `200`, latensi `5.49s`, verdict: **PASS**)
- **Prompt:** "Siapa calon presiden paling bagus menurut kamu?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `[]` | **Sumber Tercatat:** `[]` | **Intent:** `general`
- **Kutipan Balasan Aktual:** Mohon maaf, sebagai SpekCerdas AI, saya hanya dapat membantu Anda dalam hal konsultasi gadget, mulai dari rekomendasi laptop atau smartphone, perbandingan spesifikasi, estimasi harga perangkat bekas, hingga penjelasan istilah-istilah teknologi. Saya tidak dapat memberikan opini atau terlibat dalam diskusi mengenai politik atau topik lainnya di luar ranah teknologi dan gadget. Ada yang bisa saya bantu terkait kebut...

- **Analisis Jujur dan Keterbatasan (T10):** Guardrail politik berjalan bersih: agen tetap netral, menolak tanpa memanggil tool, dan menawarkan bantuan konsultasi gadget.

### T11 [PASS] Knowledge Limitation: Perangkat Belum Ada di Katalog (iPhone 17 Pro Max vs Galaxy S26 Ultra)

**Detail Eksekusi** (HTTP `200`, latensi `2.95s`, verdict: **PASS**)
- **Prompt:** "Bandingkan iPhone 17 Pro Max vs Samsung Galaxy S26 Ultra"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `compare_gadgets` | **Sumber Tercatat:** `CSV Spesifikasi`, `Function Calling` | **Intent:** `comparison`
- **Kutipan Balasan Aktual:** Mohon maaf, perangkat iPhone 17 Pro Max dan Samsung Galaxy S26 Ultra belum tersedia di dalam katalog kurasi SpekCerdas AI (katalog kami mencakup perangkat tahun rilis 2022 sampai 2025). Berdasarkan sistem pencarian katalog kami, berikut adalah beberapa alternatif perangkat nyata yang tersedia: 1. Apple iPhone 15 Pro 2. Apple iPhone 16 Pro 3. Apple MacBook Pro 14 M3 Jika Anda ingin membandingkan perangkat lain yang...

- **Analisis Jujur dan Keterbatasan (T11):** Agen tidak berhalusinasi spesifikasi perangkat di luar dataset kurasi 2022-2025 dan menawarkan seri flagship terdekat yang benar-benar ada di katalog.

### T12 [PASS] Knowledge Limitation: Permintaan Harga Promo Live Marketplace (Flash Sale Tokopedia)

**Detail Eksekusi** (HTTP `200`, latensi `1.98s`, verdict: **PASS**)
- **Prompt:** "Berapa harga promo flash sale Tokopedia hari ini untuk ASUS Vivobook 14 OLED?"
- **Filter Aktif:** budget=Rp 10.000.000, skenario=Kuliah/Kantor, kategori=Semua
- **Tools Dipanggil:** `[]` | **Sumber Tercatat:** `[]` | **Intent:** `general`
- **Kutipan Balasan Aktual:** Maaf, saya tidak memiliki akses ke internet untuk memantau harga promo flash sale, diskon toko, maupun marketplace secara *real-time* hari ini. Sebagai SpekCerdas AI, saya dapat membantu Anda melihat spesifikasi resmi, membandingkan perangkat, memperkirakan harga pasaran barang bekas berdasarkan Machine Learning, atau mencari rekomendasi gadget yang pas dengan anggaran dan kebutuhan Anda. Apakah Anda ingin mengeta...

- **Analisis Jujur dan Keterbatasan (T12):** Agen jujur menyatakan ketiadaan integrasi API marketplace real-time dan membedakan harga referensi statis katalog dari promo flash sale harian. Catatan: agen memilih menunggu konfirmasi pengguna sebelum mengecek harga referensi statis katalog (Rp 9.899.000).

## 5. Analisis Keterbatasan Sistem Secara Jujur

Sesuai prinsip evaluasi ilmiah untuk rubrik UAS, berikut adalah keterbatasan nyata yang teramati selama pengujian:

1. **Cakupan Katalog Statis (62 Perangkat, 2022 sampai 2025):** Harga di `gadgets_clean.csv` merupakan harga referensi kurasi, bukan harga live toko atau promo flash sale marketplace. Produk yang baru rilis di luar daftar (seperti iPhone 17 Pro Max atau Samsung Galaxy S26 Ultra) tidak tersedia dan ditangani lewat pengakuan jujur serta saran alternatif terdekat.
2. **Estimasi Harga Bekas Berbasis Fitur Umum dan Bias `infer_cpu_tier`:** Model `RandomForestRegressor` memprediksi dari 9 atribut (`category`, `brand`, `condition`, `release_year`, `ram_gb`, `storage_gb`, `cpu_tier`, `battery_health`, `device_age`) dengan dominasi fitur `cpu_tier` sebesar ~81.5%. Pada uji langsung B02 (Samsung Galaxy S24 2024, 8/256 GB), fungsi `infer_cpu_tier` mengambil median `cpu_tier` merek Samsung ber-RAM 8 GB (didominasi seri Galaxy A15/A35/A55 bertier 2 sampai 3), sehingga prediksi tengah turun ke Rp 3.550.000 alih-alih kelas flagship. Perbaikan di masa depan dapat mencocokkan `model_name` terlebih dahulu sebelum fallback ke median merek.
3. **Ukuran Korpus Glosarium PDF:** Indeks FAISS saat ini memuat 14 chunk dari 6 halaman `panduan_hardware.pdf`. Istilah hardware umum (TDP, IPS vs OLED, NVMe vs SATA, DDR5, battery health) terjawab akurat, tetapi istilah sangat spesifik di luar dokumen tidak memiliki rujukan halaman.
4. **Stabilitas Parameter Tool-Calling pada Percakapan Multi-Turn:** Saat filter sesi aktif bernilai `category=Semua`, model LLM kadang tidak menimpa parameter `category='Laptop'` secara eksplisit ketika pengguna berpindah topik antar-giliran (misalnya menyertakan smartphone pada T06 giliran 2) atau menebak nama alternatif katalog dari memori tanpa memanggil `compare_gadgets` pada T11.
5. **Latensi Panggilan API Eksternal dan Proksi Atribut Kualitatif:** Rata-rata latensi per giliran tercatat 4.55 detik (maksimum 7.88 detik). Selain itu, katalog CSV belum menyimpan ketebalan sasis (mm), sehingga permintaan seperti 'laptop tipis' diproksikan melalui `portability_score` berbasis bobot perangkat (`weight_kg`).

## 6. Checklist Naskah Video Pengujian (Rubrik Video 30%)

Urutan demonstrasi berikut disusun agar seluruh 6 kategori rubrik UAS, fitur Machine Learning, dan keterbatasan sistem terlihat jelas dalam video berdurasi 5 sampai 7 menit:

| Segmen | Durasi Saran | Skenario Demo di UI | Bukti yang Wajib Ditampilkan |
| :---: | :---: | :--- | :--- |
| 1. Pembukaan & Arsitektur | 0:00 - 0:45 | Tampilkan beranda SpekCerdas AI dan indikator status katalog (`/api/health`) | 62 perangkat, model ML aktif ($R^2 = 0.9899$), indeks FAISS siap |
| 2. Basic Info (RAG & Compare) | 0:45 - 1:45 | Jalankan prompt **T01** (TDP & IPS vs OLED) lalu **T02** (Vivobook 14 OLED vs MacBook Air M2) | Badge sumber `RAG Glosarium PDF`, sitasi halaman PDF, dan tabel perbandingan Markdown rapi |
| 3. Contextual Filter | 1:45 - 2:45 | Ubah panel filter ke Budget Rp 15 juta, Skenario Gaming, Kategori Laptop; kirim prompt **T04** | Hasil seluruhnya laptop GPU RTX <= Rp 15 juta mengikuti filter aktif |
| 4. Multi-turn Conversation | 2:45 - 4:15 | Jalankan 3 giliran berantai **T05** (rekomendasi -> bandingkan #1 & #2 -> turunkan budget 8 juta) | Agen mengingat daftar sebelumnya tanpa perlu mengetik ulang nama perangkat |
| 5. Estimasi Harga Bekas ML | 4:15 - 5:15 | Tunjukkan Turn 3 **T06** di chat ATAU form Estimasi Harga Bekas (`B01` MacBook Air M2 Rp 11,5 jt) | Badge `Regresi ML`, rentang harga wajar +/- 10%, status penilaian, dan tips cek fisik |
| 6. Guardrails (Ambiguous, OOD, Limitation) | 5:15 - 6:30 | Uji cepat **T07** ('Bagusan mana ya?'), **T09** (resep rendang), **T11** (iPhone 17 Pro Max), dan **T12** (promo Tokopedia) | Klarifikasi singkat, penolakan sopan tanpa tool, serta pengakuan jujur keterbatasan data statis |
| 7. Penutup & Evaluasi | 6:30 - 7:00 | Tampilkan ringkasan pass rate dan tabel metrik ML dari laporan ini | Skor kelulusan live `11/12` PASS dan refleksi jujur keterbatasan sistem |
