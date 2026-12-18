from contextvars import ContextVar
import json
import re
from typing import Any

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import (
    DEFAULT_LLM_MODEL,
    FALLBACK_LLM_MODEL,
    get_gemini_api_key,
)
from core.formatter import format_device_record, format_idr
from core.ml_engine import evaluate_used_price
from core.rag_engine import search_hardware_glossary
from core.retriever import (
    compare_devices,
    load_gadgets_df,
    retrieve_diversified_devices,
)
from core.router import route_intent
from core.state import (
    ChatTurnResult,
    ComparisonPayload,
    FilterState,
    IntentType,
    RecommendationCard,
    RoutedIntent,
    UsedPriceValuation,
)

_TURN_COLLECTOR: ContextVar[dict[str, Any] | None] = ContextVar(
    "spekcerdas_turn_collector", default=None
)


def _get_collector() -> dict[str, Any]:
    col = _TURN_COLLECTOR.get()
    if col is None:
        return {}
    return col


@tool
def tool_rekomendasi_gadget(
    max_budget: int,
    scenario: str,
    category: str = "Semua",
    explicit_brands_csv: str = "",
) -> str:
    """Cari gadget terbaik yang terstratifikasi kategori dan beragam merek sesuai anggaran (IDR), skenario, dan kategori."""
    try:
        df = load_gadgets_df()
        explicit_brands = [
            b.strip() for b in explicit_brands_csv.split(",") if b.strip()
        ]
        rows = retrieve_diversified_devices(
            df=df,
            max_budget=max_budget,
            scenario=scenario,
            category=category,
            top_k=3,
            explicit_brands=explicit_brands,
        )
    except Exception as exc:
        return f"GAGAL_REKOMENDASI: {exc}"

    if not rows:
        min_price = int(df["price_idr"].min()) if not df.empty else 0
        return (
            f"TIDAK_DITEMUKAN: Tidak ada perangkat kategori '{category}' dengan harga <= {format_idr(max_budget)}. "
            f"Harga terendah di katalog adalah {format_idr(min_price)}."
        )

    formatted_rows = [format_device_record(r) for r in rows]
    collector = _get_collector()
    collector["recommendations"] = formatted_rows
    collector.setdefault("sources", set()).add("CSV Spesifikasi")

    lines = [
        f"Kandidat teratas (skenario={scenario}, kategori={category}, budget_maks={format_idr(max_budget)}):"
    ]
    for idx, item in enumerate(formatted_rows, start=1):
        lines.append(
            f"{idx}. [{item['device_id']}] {item['name']} ({item['category']}, {item['release_year']}) | "
            f"Harga: {item['price_display']} | Match: {item['match_score']}/100 | "
            f"CPU: {item['cpu']} | GPU: {item['gpu']} | RAM/Storage: {item['ram_storage_display']} | "
            f"Layar: {item['screen_display']} | Bobot: {item['weight_display']} | Baterai: {item['battery_display']} | TDP: {item['tdp_display']}"
        )
    return "\n".join(lines)


@tool
def tool_bandingkan_gadget(device_a: str, device_b: str) -> str:
    """Bandingkan dua laptop atau smartphone secara head-to-head dari katalog SpekCerdas AI."""
    try:
        df = load_gadgets_df()
        res = compare_devices(df=df, device_a=device_a, device_b=device_b)
    except Exception as exc:
        return f"GAGAL_BANDINGKAN: {exc}"

    if not res["found"]:
        missing_str = ", ".join(res["missing"])
        sugg_parts = [
            f"Saran untuk '{name}': {', '.join(items)}"
            for name, items in res["suggestions"].items()
            if items
        ]
        return f"PERANGKAT_TIDAK_DITEMUKAN: {missing_str}. {' | '.join(sugg_parts)}"

    fmt_a = format_device_record(res["device_a"])
    fmt_b = format_device_record(res["device_b"])
    collector = _get_collector()
    collector["comparison"] = {"device_a": fmt_a, "device_b": fmt_b}
    collector.setdefault("sources", set()).add("CSV Spesifikasi")

    return (
        f"Perbandingan Katalog:\n"
        f"- A: {fmt_a['name']} ({fmt_a['category']}, {fmt_a['release_year']}) | Harga: {fmt_a['price_display']} | "
        f"CPU: {fmt_a['cpu']} | GPU: {fmt_a['gpu']} | RAM/Storage: {fmt_a['ram_storage_display']} | "
        f"Layar: {fmt_a['screen_display']} | Baterai: {fmt_a['battery_display']} | Bobot: {fmt_a['weight_display']} | TDP: {fmt_a['tdp_display']}\n"
        f"- B: {fmt_b['name']} ({fmt_b['category']}, {fmt_b['release_year']}) | Harga: {fmt_b['price_display']} | "
        f"CPU: {fmt_b['cpu']} | GPU: {fmt_b['gpu']} | RAM/Storage: {fmt_b['ram_storage_display']} | "
        f"Layar: {fmt_b['screen_display']} | Baterai: {fmt_b['battery_display']} | Bobot: {fmt_b['weight_display']} | TDP: {fmt_b['tdp_display']}"
    )


@tool
def tool_estimasi_harga_bekas(
    brand: str,
    category: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price: int | None = None,
    cpu_tier: int | None = None,
) -> str:
    """Taksir rentang harga pasar wajar gadget bekas menggunakan model regresi ML. Isi offered_price=None jika user tidak menyebut harga tawaran."""
    try:
        valuation = evaluate_used_price(
            brand=brand,
            category=category,
            release_year=release_year,
            ram_gb=ram_gb,
            storage_gb=storage_gb,
            condition=condition,
            battery_health=battery_health,
            offered_price=offered_price,
            cpu_tier=cpu_tier,
        )
    except Exception as exc:
        return f"GAGAL_ESTIMASI: {exc}"

    collector = _get_collector()
    collector["valuation"] = valuation
    collector.setdefault("sources", set()).add("Model Regresi ML")

    offered_line = (
        f"Harga Tawaran: {format_idr(valuation.offered_price_idr)} (Selisih {valuation.diff_pct:+.1f}%)"
        if valuation.offered_price_idr is not None and valuation.diff_pct is not None
        else "Harga Tawaran: Tidak disebutkan"
    )
    return (
        f"Estimasi ML ({valuation.brand} {valuation.category} {valuation.release_year}, "
        f"{valuation.ram_gb}GB/{valuation.storage_gb}GB, Kondisi {valuation.condition}, Battery {valuation.battery_health}%):\n"
        f"- Rentang Wajar: {format_idr(valuation.low_price_idr)} s.d. {format_idr(valuation.high_price_idr)} "
        f"(Nilai Tengah: {format_idr(valuation.predicted_price_idr)})\n"
        f"- {offered_line}\n"
        f"- Status: {valuation.verdict_detail}\n"
        f"- Tips: {'; '.join(valuation.tips)}"
    )


@tool
def tool_glosarium_hardware(query: str) -> str:
    """Cari penjelasan istilah hardware (TDP, chipset, IPS vs OLED, AMOLED, DDR4/DDR5, NVMe, battery health) dari panduan_hardware.pdf via FAISS."""
    try:
        hits = search_hardware_glossary(query=query, k=4)
    except Exception as exc:
        return f"GAGAL_RAG: {exc}"

    if not hits:
        return "TIDAK_DITEMUKAN: Tidak ada informasi relevan di panduan_hardware.pdf."

    collector = _get_collector()
    collector.setdefault("sources", set()).add("RAG Glosarium PDF")

    return "\n\n".join(
        f"[panduan_hardware.pdf hal. {h['page'] + 1}]\n{h['content']}"
        for h in hits
    )


TOOLS = [
    tool_rekomendasi_gadget,
    tool_bandingkan_gadget,
    tool_estimasi_harga_bekas,
    tool_glosarium_hardware,
]


def extract_text(content: Any) -> str:
    """Safely extract plain text from LangChain AIMessage.content (str or list[dict])."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts).strip()
    return str(content).strip()


def _trim_history(chat_history: list, max_messages: int = 10) -> list:
    return [
        msg
        for msg in chat_history
        if isinstance(msg, (HumanMessage, AIMessage))
    ][-max_messages:]


def _build_system_prompt(routed: RoutedIntent) -> str:
    formatted_budget = f"{routed.effective_budget:,}".replace(",", ".")
    brands_hint = (
        f"\n- Merek yang disebut user: {', '.join(routed.explicit_brands)}"
        if routed.explicit_brands
        else ""
    )

    return f"""Kamu adalah SpekCerdas AI, asisten gadget (laptop & smartphone) berbahasa Indonesia yang cerdas, objektif, santai tapi presisi, setara pengalaman Gemini Web dan Perplexity AI.

## Konteks Batasan Diam-Diam (JANGAN PERNAH DIBACAKAN KE USER)
- Intent Terdeteksi: {routed.intent.value}
- Anggaran Efektif: Rp {formatted_budget} ({routed.effective_budget} IDR)
- Skenario Efektif: {routed.effective_scenario}
- Kategori Efektif: {routed.effective_category}{brands_hint}

## Aturan Persona & Gaya Bicara
1. JANGAN PERNAH membocorkan, mengulang, atau menyebut kata "filter aktif", "sidebar", atau membacakan anggaran/mode/skenario secara mekanis (contoh TERLARANG: "Berdasarkan filter aktif Anda..."). Gunakan batasan di atas secara diam-diam saat memanggil tool.
2. Gunakan bahasa Indonesia yang natural, lugas, dan tidak bertele-tele. Hindari kalimat klise bot ("Tentu! Sebagai asisten AI...").
3. Gunakan satuan manusiawi dari hasil tool (gram untuk bobot di bawah 1 kg, kg untuk di atas 1 kg, Rp dengan pemisah titik).

## Aturan Tool & Guardrail Kejujuran
- Rekomendasi: WAJIB panggil `tool_rekomendasi_gadget` dengan nilai PERSIS `max_budget={routed.effective_budget}`, `scenario="{routed.effective_scenario}"`, `category="{routed.effective_category}"` (JANGAN mengubah `"Semua"` menjadi `"Laptop"` atau `"Smartphone"` sendiri bila user hanya menyebut "gadget"). Isi `explicit_brands_csv` bila user menyebut merek tertentu.
- Perbandingan: WAJIB panggil `tool_bandingkan_gadget`.
- Cek Harga Bekas: WAJIB panggil `tool_estimasi_harga_bekas` bila tahun rilis, RAM, dan storage sudah diketahui. Jika user belum menyebut detail seperti tahun rilis/RAM/storage/kondisi, tanyakan singkat dan ramah spesifikasi yang kurang sambil beri tahu bahwa user juga bisa mengisi form cepat "Cek Bekas" di bar atas.
- Glosarium / Istilah Teknis: WAJIB panggil `tool_glosarium_hardware`.
- Jika `TIDAK_DITEMUKAN` / `PERANGKAT_TIDAK_DITEMUKAN`, nyatakan jujur dan tawarkan alternatif terdekat dari katalog. Jika pertanyaan di luar topik gadget/hardware/harga, tolak singkat dengan ramah.

## Format Output Terstruktur (JSON Opsional yang Aman)
Untuk jawaban berbasis data (rekomendasi, perbandingan, cek harga bekas, glosarium), berikan JSON valid berikut TANPA markdown lain di luar JSON agar kartu visual UI tampil kaya:
{{
  "narrative": "Ringkasan naratif singkat (2-4 kalimat, langsung ke inti dan kesimpulan objektif; kartu detail perangkat sudah ditampilkan otomatis di bawah narasi jadi jangan mengulang daftar bullet panjang).",
  "card_notes": [
    {{
      "device_id": "ID persis dari hasil tool, mis. LPT-009",
      "why_it_fits": "1 kalimat ringkas kenapa cocok untuk kebutuhan user",
      "tradeoff": "1 kekurangan jujur agar objektif"
    }}
  ],
  "follow_ups": ["2-3 saran pertanyaan lanjutan singkat yang natural"]
}}"""


def _default_tradeoff(item: dict[str, Any]) -> str:
    if item["category"] == "Laptop":
        if item["gpu_tier"] <= 2:
            return "Mengandalkan GPU terintegrasi, kurang ideal untuk game AAA atau render 3D berat."
        if "kg" in item["weight_display"] and float(item["weight_display"].split()[0]) >= 2.0:
            return f"Bobot {item['weight_display']} terasa cukup berat untuk dibawa mobilitas tinggi."
        if item["ram_gb"] <= 8:
            return "RAM bawaan 8 GB cukup ketat untuk multitasking berat tanpa upgrade."
    else:
        if item["ram_gb"] <= 6:
            return f"Kapasitas RAM {item['ram_gb']} GB lebih terbatas untuk jangka panjang dibanding opsi 8-12 GB."
    return "Periksa garansi resmi serta ketersediaan varian kapasitas sebelum membeli."


def _default_why_fits(item: dict[str, Any], scenario: str) -> str:
    return (
        f"Kombinasi {item['cpu']} dan {item['ram_storage_display']} "
        f"seimbang untuk skenario {scenario} di kelas {item['price_display']}."
    )


def _default_follow_ups(
    intent: IntentType,
    cards: list[RecommendationCard],
    routed: RoutedIntent,
) -> list[str]:
    if intent == IntentType.RECOMMENDATION and len(cards) >= 2:
        follow = [
            f"Bandingkan {cards[0].name} vs {cards[1].name}",
        ]
        if routed.effective_category == "Semua":
            follow.append("Tampilkan khusus Laptop saja")
        else:
            follow.append(f"Taksir harga bekas {cards[0].brand} 2 tahun lagi")
        follow.append("Jelaskan arti TDP dan beda IPS vs OLED")
        return follow[:3]
    if intent == IntentType.COMPARISON:
        return [
            "Rekomendasikan alternatif di bawah Rp 12 juta",
            "Jelaskan pengaruh TDP terhadap baterai",
        ]
    if intent == IntentType.USED_PRICE_ML:
        return [
            "Cari alternatif baru di kisaran harga yang sama",
            "Apa risiko jika battery health di bawah 80%?",
        ]
    if intent == IntentType.GLOSSARY:
        return [
            "Rekomendasikan laptop layar OLED di bawah 15 juta",
            "Bandingkan laptop ultrabook vs laptop gaming",
        ]
    return []


def _parse_structured_reply(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence.group(1) if fence else cleaned
    if not candidate.startswith("{"):
        brace_match = re.search(r"(\{.*\})", candidate, flags=re.DOTALL)
        candidate = brace_match.group(1) if brace_match else ""

    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _invoke_gemini(
    messages: list,
    system_prompt: str | None = None,
    use_tools: bool = True,
    collector: dict[str, Any] | None = None,
) -> str:
    get_gemini_api_key()
    last_exc: Exception | None = None

    for model_name in (DEFAULT_LLM_MODEL, FALLBACK_LLM_MODEL):
        if collector is not None:
            collector["recommendations"] = []
            collector["comparison"] = None
            collector["valuation"] = None
            collector["sources"] = set()
        try:
            llm = ChatGoogleGenerativeAI(model=model_name)
            if not use_tools:
                full_msgs = (
                    [SystemMessage(content=system_prompt)] + messages
                    if system_prompt
                    else messages
                )
                res = llm.invoke(full_msgs)
                text = extract_text(res.content)
                if text:
                    return text
            else:
                agent = create_agent(
                    model=llm,
                    tools=TOOLS,
                    system_prompt=system_prompt or "",
                )
                res = agent.invoke({"messages": messages})
                text = extract_text(res["messages"][-1].content)
                if text:
                    return text
        except Exception as exc:
            last_exc = exc
            continue

    raise RuntimeError(f"Gagal memanggil model Gemini: {last_exc}")


def run_super_app_turn(
    user_input: str,
    chat_history: list,
    filter_state: FilterState,
) -> ChatTurnResult:
    """Execute one Super App AI turn with intent routing, anti-bias retrieval, and defensive structured rendering."""
    routed = route_intent(user_input, filter_state)
    trimmed_history = _trim_history(chat_history)

    if routed.intent == IntentType.CASUAL_CHAT:
        casual_prompt = (
            "Kamu adalah SpekCerdas AI, asisten gadget (laptop & smartphone) yang santai, ramah, dan to the point. "
            "Jika user mengirim sapaan/pesan singkat (seperti 'p', 'halo', 'makasih'), balas hangat dalam maksimal 1-2 kalimat pendek "
            "tanpa menyebut filter apapun dan tanpa menawarkan daftar menu. "
            "Jika user bertanya di luar topik gadget, hardware, atau harga perangkat (misal resep masakan atau politik), "
            "tolak dengan sopan dalam 1-2 kalimat santai dan arahkan kembali ke konsultasi gadget."
        )
        reply = _invoke_gemini(
            trimmed_history + [HumanMessage(content=user_input)],
            system_prompt=casual_prompt,
            use_tools=False,
        )
        return ChatTurnResult(intent=IntentType.CASUAL_CHAT, narrative=reply)

    collector: dict[str, Any] = {
        "recommendations": [],
        "comparison": None,
        "valuation": None,
        "sources": set(),
    }
    token = _TURN_COLLECTOR.set(collector)
    try:
        raw_reply = _invoke_gemini(
            trimmed_history + [HumanMessage(content=user_input)],
            system_prompt=_build_system_prompt(routed),
            use_tools=True,
            collector=collector,
        )
    finally:
        _TURN_COLLECTOR.reset(token)

    parsed = _parse_structured_reply(raw_reply)
    narrative = (
        str(parsed.get("narrative", "")).strip()
        if parsed and parsed.get("narrative")
        else raw_reply
    )

    notes_by_id: dict[str, dict[str, str]] = {}
    if parsed and isinstance(parsed.get("card_notes"), list):
        for note in parsed["card_notes"]:
            if isinstance(note, dict) and note.get("device_id"):
                notes_by_id[str(note["device_id"])] = {
                    "why_it_fits": str(note.get("why_it_fits", "")).strip(),
                    "tradeoff": str(note.get("tradeoff", "")).strip(),
                }

    cards: list[RecommendationCard] = []
    for item in collector.get("recommendations", []):
        dev_id = str(item["device_id"])
        note = notes_by_id.get(dev_id, {})
        cards.append(
            RecommendationCard(
                device_id=dev_id,
                name=item["name"],
                brand=item["brand"],
                category=item["category"],
                release_year=item["release_year"],
                price_idr=item["price_idr"],
                price_display=item["price_display"],
                match_score=item["match_score"],
                cpu_display=item["cpu"],
                ram_storage_display=item["ram_storage_display"],
                weight_screen_display=item["weight_screen_display"],
                why_it_fits=note.get("why_it_fits")
                or _default_why_fits(item, routed.effective_scenario),
                tradeoff=note.get("tradeoff") or _default_tradeoff(item),
            )
        )

    comparison = None
    if collector.get("comparison"):
        comp = collector["comparison"]
        comparison = ComparisonPayload(
            device_a=comp["device_a"],
            device_b=comp["device_b"],
        )

    valuation: UsedPriceValuation | None = collector.get("valuation")

    follow_ups: list[str] = []
    if parsed and isinstance(parsed.get("follow_ups"), list):
        follow_ups = [
            str(x).strip() for x in parsed["follow_ups"] if str(x).strip()
        ][:3]
    if not follow_ups:
        follow_ups = _default_follow_ups(routed.intent, cards, routed)

    data_sources = sorted(collector.get("sources", set()))

    return ChatTurnResult(
        intent=routed.intent,
        narrative=narrative,
        recommendations=cards,
        comparison=comparison,
        valuation=valuation,
        data_sources=data_sources,
        follow_ups=follow_ups,
    )


def explain_used_valuation(val: UsedPriceValuation) -> str:
    """Generate a concise natural Indonesian explanation for a quick ML valuation form result."""
    fallback = (
        f"Berdasarkan model regresi harga bekas, nilai pasar wajar untuk **{val.brand} {val.category} "
        f"{val.release_year}** ({val.ram_gb} GB / {val.storage_gb} GB, kondisi {val.condition}, "
        f"baterai {val.battery_health}%) berada di kisaran **{format_idr(val.low_price_idr)} – "
        f"{format_idr(val.high_price_idr)}** (estimasi tengah **{format_idr(val.predicted_price_idr)}**). "
        f"Status tawaran: **{val.verdict_detail}**."
    )
    try:
        prompt = (
            f"Buat penjelasan singkat (2-3 kalimat natural bahasa Indonesia, tanpa bullet panjang) "
            f"tentang hasil prediksi ML gadget bekas ini:\n"
            f"- Perangkat: {val.brand} {val.category} rilis {val.release_year}, RAM {val.ram_gb} GB, Storage {val.storage_gb} GB\n"
            f"- Kondisi: {val.condition}, Battery Health: {val.battery_health}%\n"
            f"- Rentang Wajar ML: {format_idr(val.low_price_idr)} - {format_idr(val.high_price_idr)} (tengah {format_idr(val.predicted_price_idr)})\n"
            f"- Tawaran: {format_idr(val.offered_price_idr)} ({val.diff_pct:+.1f}%), Status: {val.verdict_detail}\n"
            f"Beri saran negosiasi atau pengecekan paling relevan dalam 1 kalimat penutup."
        )
        text = _invoke_gemini(
            [HumanMessage(content=prompt)],
            system_prompt="Kamu adalah SpekCerdas AI, asisten gadget yang objektif dan ringkas.",
            use_tools=False,
        )
        return text or fallback
    except Exception:
        return fallback
