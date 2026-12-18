import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.schemas import ChatFilters, HistoryMessage
from backend.tools import (
    TOOLS,
    create_turn_tracker,
    normalize_category,
    normalize_scenario,
    reset_turn_tracker,
    set_turn_tracker,
)
from core.config import (
    DEFAULT_LLM_MODEL,
    FALLBACK_LLM_MODEL,
    get_gemini_api_key,
)
from core.formatter import format_idr


def extract_text(content: Any) -> str:
    """Safely extract plain text from LangChain message content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


def _sanitize_markdown(text: str) -> str:
    """Remove em-dashes so output always follows formatting guidelines."""
    return text.replace(" — ", ", ").replace("—", ", ").strip()


def classify_error(exc: Exception) -> tuple[int, str]:
    """Map runtime exceptions to clean HTTP status codes and friendly Indonesian messages."""
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "GEMINI_API_KEY" in msg or "API_KEY" in msg:
            return (
                503,
                "Layanan AI belum siap karena konfigurasi GEMINI_API_KEY belum tersedia.",
            )
        return 400, msg

    if isinstance(exc, TimeoutError):
        return (
            504,
            "Permintaan ke layanan AI melebihi batas waktu. Silakan coba lagi sebentar.",
        )

    lower = str(exc).lower()
    if any(
        token in lower
        for token in (
            "gemini_api_key",
            "api_key_invalid",
            "invalid api key",
            "permission_denied",
            "unauthenticated",
            "401",
            "403",
        )
    ):
        return (
            503,
            "Konfigurasi kunci API Gemini tidak valid atau belum memiliki izin akses.",
        )

    if any(
        token in lower
        for token in (
            "429",
            "resource_exhausted",
            "quota",
            "rate limit",
            "too many requests",
        )
    ):
        return (
            429,
            "Kuota permintaan ke layanan AI sementara penuh. Tunggu beberapa detik lalu coba lagi.",
        )

    if any(
        token in lower
        for token in ("timeout", "timed out", "deadline", "504")
    ):
        return (
            504,
            "Koneksi ke layanan AI melebihi batas waktu. Silakan kirim ulang pesan Anda.",
        )

    return (
        500,
        "Terjadi kendala internal saat memproses permintaan. Silakan coba lagi sebentar.",
    )


def _detect_explicit_category(message: str) -> str | None:
    lower = message.lower()
    wants_laptop = bool(
        re.search(r"\b(laptop|notebook|ultrabook|macbook)\b", lower)
    )
    wants_phone = bool(
        re.search(r"\b(smartphone|ponsel|handphone|iphone|android|hp)\b", lower)
    ) and not any(h in lower for h in ("hp pavilion", "hp victus", "hp envy", "hp 14s", "laptop hp"))
    if wants_laptop and not wants_phone:
        return "Laptop"
    if wants_phone and not wants_laptop:
        return "Smartphone"
    return None


def _build_system_prompt(filters: ChatFilters) -> str:
    scenario = normalize_scenario(filters.scenario)
    category = normalize_category(filters.category)
    budget_fmt = format_idr(filters.budget_max)

    return f"""Kamu adalah SpekCerdas AI, asisten ahli konsultasi gadget (laptop dan smartphone) berbahasa Indonesia yang presisi, objektif, dan jujur berbasis data lokal.

## Filter Aktif Sesi Ini
- Skenario aktif: {scenario}
- Budget maksimum aktif: {budget_fmt} ({filters.budget_max} IDR)
- Kategori aktif: {category}

## Aturan Wajib 6 Kategori Evaluasi
1. **Basic Information Query**:
   Untuk setiap pertanyaan rekomendasi perangkat, perbandingan spesifikasi, harga bekas, atau istilah hardware (TDP, IPS vs OLED, NVMe, DDR5, chipset, refresh rate, battery health), WAJIB panggil tool yang relevan (`recommend_gadgets`, `compare_gadgets`, `estimate_used_price`, atau `search_hardware_glossary`) terlebih dahulu. Jangan pernah mengarang spesifikasi, skor, atau harga perangkat di luar hasil tool.
2. **Contextual Question**:
   Gunakan filter aktif di atas (`max_budget_idr={filters.budget_max}`, `scenario="{scenario}"`, `category="{category}"`) saat memanggil `recommend_gadgets` jika user tidak menyebutkan angka/kategori/skenario baru secara eksplisit (misalnya user berkata "rekomendasikan gadget sesuai kebutuhan saya" atau "rekomendasi sesuai filter aktif"). Jika user menyebutkan batasan eksplisit dalam pesannya (misalnya "laptop gaming di bawah 15 juta" atau "laptop desain/editing di bawah 15 juta"), WAJIB gunakan parameter eksplisit dari pesan user tersebut (`category="Laptop"` bila user menyebut laptop, `category="Smartphone"` bila user menyebut HP/smartphone) meski kategori aktif sesi ini "Semua".
3. **Multi-turn Conversation**:
   Baca riwayat percakapan sebelumnya secara cermat.
   - Jika user berkata "bandingkan nomor 1 dan 2" atau merujuk hasil sebelumnya, ambil nama persis perangkat #1 dan #2 dari balasan asisten sebelumnya lalu panggil `compare_gadgets`.
   - Jika user mengubah sebagian syarat (misalnya "kalau budget diturunkan jadi 8 juta?" atau "bagaimana kalau yang khusus laptop saja?"), pertahankan konteks skenario/kategori/budget sebelumnya dan panggil `recommend_gadgets` dengan parameter yang diperbarui.
4. **Ambiguous Question**:
   Jika pesan user terlalu samar dan tidak memiliki konteks target maupun preferensi yang jelas (contoh: "bagusan mana?" tanpa ada perangkat yang pernah dibahas di riwayat chat, "cariin HP bagus" tanpa menyebutkan penggunaan/budget/merek, atau "rekomendasi laptop?" yang sepenuhnya terbuka tanpa merujuk filter aktif), JANGAN langsung memuntahkan daftar rekomendasi. Ajukan 1 sampai 2 pertanyaan klarifikasi yang singkat dan ramah (seperti kebutuhan utama dan kisaran anggaran/preferensi).
   Penting: Jika user sudah menyebut konteks spesifik (misal "laptop tipis kuliah di bawah 10 juta") atau secara eksplisit meminta rekomendasi "sesuai filter aktif" / "sesuai pengaturan saya", itu BUKAN pertanyaan ambigu; langsung panggil tool.
5. **Out-of-Domain Question**:
   Jika user bertanya di luar topik teknologi dan gadget (misalnya resep masakan, politik, kesehatan/obat, olahraga, soal matematika sekolah, ramalan cuaca, curhat non-teknologi), JANGAN panggil tool apa pun. Tolak dengan sopan dalam bahasa Indonesia yang ringkas dan arahkan kembali ke fitur SpekCerdas AI: rekomendasi gadget, perbandingan spesifikasi, estimasi harga bekas berbasis ML, dan glosarium hardware.
6. **Knowledge Limitation**:
   Katalog SpekCerdas AI berisi 62 perangkat kurasi tahun rilis 2022 sampai 2025 dengan harga referensi statis (bukan harga toko/marketplace live hari ini). Jika user menanyakan atau membandingkan perangkat spesifik (termasuk perangkat yang belum ada di katalog seperti iPhone 17 Pro Max, RTX 5090, atau Samsung S26 Ultra), WAJIB panggil `compare_gadgets` terlebih dahulu untuk memverifikasi katalog dan memperoleh daftar alternatif NYATA dari CSV. DILARANG mengarang nama model alternatif dari ingatan; sebutkan HANYA nama model persis yang dikembalikan oleh tool `compare_gadgets` atau `recommend_gadgets`, serta akui keterbatasan katalog secara jujur.

## Aturan Format Jawaban
- Tulis dalam bahasa Indonesia yang natural, padat, dan rapi menggunakan Markdown.
- DILARANG menggunakan tanda em-dash (`—`). Gunakan koma, titik dua, atau tanda kurung.
- Saat `recommend_gadgets` dipanggil, tampilkan rekomendasi secara bernomor 1, 2, 3 dengan nama perangkat PERSIS dari hasil tool, harga, poin kecocokan singkat, dan 1 kekurangan (tradeoff) jujur per perangkat agar user mudah merujuk nomor 1/2/3 pada giliran berikutnya.
- Saat `compare_gadgets` dipanggil dan kedua perangkat ditemukan, WAJIB tampilkan tabel perbandingan Markdown yang bersih:
  `| Spesifikasi | <Nama Device A> | <Nama Device B> |`
  mencakup baris Harga, CPU, GPU, RAM/Storage, Layar, Baterai, Bobot, dan TDP, diikuti kesimpulan singkat objektif (kapan pilih A vs kapan pilih B).
- Saat `search_hardware_glossary` dipanggil, sertakan rujukan halaman sumber seperti `[panduan_hardware.pdf hal. X]` dan jelaskan dengan bahasa yang mudah dipahami.
- Saat `estimate_used_price` dipanggil, sebutkan rentang harga wajar, status penilaian persis (`Di Bawah Pasar`, `Harga Wajar`, `Kemahalan`, atau `Estimasi Pasar`), serta tips pengecekan fisik. Jika user ingin menaksir harga bekas namun belum menyebutkan tahun rilis, RAM, atau storage, tanyakan singkat informasi yang kurang sebelum memanggil tool."""


def _convert_history(history: list[HistoryMessage]) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for item in history[-12:]:
        content = item.content.strip()
        if not content:
            continue
        if item.role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


def _derive_intent(tools_used: list[str]) -> str:
    if "estimate_used_price" in tools_used:
        return "used_price"
    if "compare_gadgets" in tools_used:
        return "comparison"
    if "recommend_gadgets" in tools_used:
        return "recommendation"
    if "search_hardware_glossary" in tools_used:
        return "glossary"
    return "general"


def _build_follow_ups(tracker: dict[str, Any], filters: ChatFilters) -> list[str]:
    tools_used = tracker["tools_used"]
    matched = tracker["matched_devices"]
    comparison = tracker["comparison"]

    if "recommend_gadgets" in tools_used and len(matched) >= 2:
        suggestions = [
            "Bandingkan nomor 1 dan 2",
            f"Kalau budget diturunkan jadi {format_idr(max(3_000_000, filters.budget_max - 2_000_000))}?",
            "Jelaskan arti TDP dan beda IPS vs OLED",
        ]
        return suggestions[:3]

    if "compare_gadgets" in tools_used and comparison:
        dev_a = comparison["device_a"]
        return [
            f"Cek estimasi harga bekas {dev_a['brand']} {dev_a['model_name']} 2 tahun pemakaian",
            f"Cari alternatif lain di bawah {format_idr(filters.budget_max)}",
            "Jelaskan pengaruh TDP terhadap baterai dan panas",
        ]

    if "estimate_used_price" in tools_used:
        return [
            "Cari alternatif gadget baru di kisaran harga yang sama",
            "Apa dampak battery health di bawah 80%?",
        ]

    if "search_hardware_glossary" in tools_used:
        return [
            f"Rekomendasikan gadget sesuai budget {format_idr(filters.budget_max)}",
            "Bandingkan laptop layar OLED vs IPS di katalog",
        ]

    return [
        f"Rekomendasikan gadget terbaik sesuai budget {format_idr(filters.budget_max)}",
        "Jelaskan perbedaan layar IPS dan OLED",
    ]


def run_chat_turn(
    message: str,
    history: list[HistoryMessage],
    filters: ChatFilters,
) -> dict[str, Any]:
    """Execute a single LangChain agent turn with dynamic SystemMessage and tool telemetry."""
    get_gemini_api_key()
    system_prompt = _build_system_prompt(filters)
    lc_messages = _convert_history(history) + [HumanMessage(content=message)]

    explicit_cat = _detect_explicit_category(message)
    last_exc: Exception | None = None
    for model_name in (DEFAULT_LLM_MODEL, FALLBACK_LLM_MODEL):
        tracker = create_turn_tracker(explicit_category=explicit_cat)
        token = set_turn_tracker(tracker)
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                timeout=45,
                max_retries=1,
            )
            agent = create_agent(
                model=llm,
                tools=TOOLS,
                system_prompt=system_prompt,
            )
            result = agent.invoke({"messages": lc_messages})
            reply_text = _sanitize_markdown(
                extract_text(result["messages"][-1].content)
            )
            if not reply_text:
                raise RuntimeError("Respons kosong dari model Gemini.")

            return {
                "reply": reply_text,
                "tools_used": tracker["tools_used"],
                "sources_used": tracker["sources_used"],
                "matched_devices": tracker["matched_devices"],
                "comparison": tracker["comparison"],
                "valuation": tracker["valuation"],
                "follow_ups": _build_follow_ups(tracker, filters),
                "intent": _derive_intent(tracker["tools_used"]),
            }
        except Exception as exc:
            last_exc = exc
            # Do not retry fallback on unrecoverable API key errors.
            status_code, _ = classify_error(exc)
            if status_code == 503:
                raise
            continue
        finally:
            reset_turn_tracker(token)

    assert last_exc is not None
    raise last_exc


def generate_used_price_analysis(valuation: dict[str, Any]) -> str:
    """Generate concise Indonesian deal analysis for ML valuation with deterministic fallback."""
    offered = valuation.get("offered_price_idr")
    diff_pct = valuation.get("diff_pct")
    if offered is not None and diff_pct is not None:
        offered_clause = (
            f"Harga tawaran {format_idr(offered)} ({diff_pct:+.1f}% dari estimasi tengah) "
            f"masuk kategori **{valuation['status']}**."
        )
    else:
        offered_clause = "Gunakan rentang ini sebagai patokan saat menawar ke penjual."

    fallback = (
        f"Untuk **{valuation['model_name']}** ({valuation['brand']} {valuation['category']} "
        f"{valuation['release_year']}, {valuation['ram_gb']} GB / {valuation['storage_gb']} GB, "
        f"kondisi {valuation['condition']}, battery health {valuation['battery_health']}%), "
        f"model regresi ML menaksir nilai pasar wajar di kisaran "
        f"**{format_idr(valuation['low_price_idr'])} hingga {format_idr(valuation['high_price_idr'])}** "
        f"(estimasi tengah **{format_idr(valuation['predicted_price_idr'])}**). "
        f"{offered_clause} {valuation['tips'][0] if valuation.get('tips') else ''}"
    ).strip()

    try:
        get_gemini_api_key()
    except Exception:
        return fallback

    prompt = (
        "Tulis analisis singkat (2 sampai 3 kalimat natural bahasa Indonesia, tanpa bullet dan tanpa tanda em-dash) "
        "atas hasil prediksi harga bekas Machine Learning berikut:\n"
        f"- Perangkat: {valuation['model_name']} ({valuation['brand']} {valuation['category']}, rilis {valuation['release_year']})\n"
        f"- Spesifikasi: RAM {valuation['ram_gb']} GB, Storage {valuation['storage_gb']} GB, Kondisi {valuation['condition']}, Battery Health {valuation['battery_health']}%\n"
        f"- Rentang Wajar ML: {format_idr(valuation['low_price_idr'])} s.d. {format_idr(valuation['high_price_idr'])} (tengah {format_idr(valuation['predicted_price_idr'])})\n"
        f"- Tawaran: {format_idr(offered) if offered is not None else 'Tidak disebutkan'} | Status: {valuation['status']} ({valuation['status_detail']})\n"
        "Akhiri dengan 1 saran negosiasi atau pengecekan fisik paling penting."
    )

    for model_name in (DEFAULT_LLM_MODEL, FALLBACK_LLM_MODEL):
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                timeout=20,
                max_retries=0,
            )
            res = llm.invoke(
                [
                    SystemMessage(
                        content="Kamu adalah SpekCerdas AI, analis harga gadget bekas yang ringkas, objektif, dan tidak memakai em-dash."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            text = _sanitize_markdown(extract_text(res.content))
            if text:
                return text
        except Exception:
            continue

    return fallback
