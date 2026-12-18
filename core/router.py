import re

from core.state import FilterState, IntentType, RoutedIntent

_CASUAL_PATTERNS = re.compile(
    r"^(p+|hai+|halo+|hello+|hi+|hey+|tes+|test+|ping|pagi|siang|sore|malam|"
    r"makasih(?:\s+ya)?|terima\s*kasih|thanks|oke+|ok+|siap|mantap|assalamualaikum)[\s!?.]*$",
    re.IGNORECASE,
)

_USED_PRICE_KEYWORDS = (
    "bekas",
    "second",
    "seken",
    "harga wajar",
    "taksir",
    "kemahalan",
    "ditawari",
    "tawaran",
    "pasaran",
    "battery health",
)

_GLOSSARY_KEYWORDS = (
    "apa itu",
    "apa arti",
    "apa bedanya",
    "arti dari",
    "maksudnya",
    "jelaskan",
    "perbedaan",
    "beda ",
    "tdp",
    "oled",
    "amoled",
    "ips",
    "nvme",
    "sata",
    "ddr4",
    "ddr5",
    "lpddr",
    "chipset",
    "soc",
    "refresh rate",
    "srgb",
    "dci-p3",
    "throttling",
)

_RECOMMEND_KEYWORDS = (
    "rekomendasi",
    "rekomen",
    "rekomendasikan",
    "cariin",
    "carikan",
    "nyari",
    "cari ",
    "butuh",
    "saran",
    "terbaik",
    "opsi",
    "tampilkan",
    "filter",
    "laptop",
    "notebook",
    "ultrabook",
    "macbook",
    "smartphone",
    "ponsel",
    "iphone",
    "android",
    "gadget",
    "budget",
    "anggaran",
    "juta",
    "jutaan",
    "jt",
    "ribu",
    "rb",
)

_KNOWN_BRANDS = (
    "asus",
    "lenovo",
    "acer",
    "apple",
    "macbook",
    "iphone",
    "dell",
    "msi",
    "samsung",
    "galaxy",
    "xiaomi",
    "redmi",
    "poco",
    "oppo",
    "vivo",
    "vivobook",
    "ideapad",
    "zenbook",
    "legion",
    "nitro",
    "rog",
    "tuf",
    "victus",
    "pavilion",
    "envy",
)

_HP_LAPTOP_HINTS = ("laptop", "pavilion", "victus", "envy", "14s", "notebook")


def _extract_budget_override(text: str, default_budget: int) -> int:
    """Detect explicit Rupiah budgets inside user text (e.g. '10 juta', '3 jutaan', '500 ribu')."""
    lower = text.lower()

    rb_match = re.search(r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(?:ribu|rb)\b", lower)
    if rb_match and "juta" not in lower and "jt" not in lower:
        val = float(rb_match.group(1).replace(",", "."))
        return max(100_000, int(round(val * 1_000)))

    jt_match = re.search(
        r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(?:jutaan|juta|jt)\b", lower
    )
    if jt_match:
        num = float(jt_match.group(1).replace(",", "."))
        if "jutaan" in jt_match.group(0):
            return int(round((num + 0.99) * 1_000_000))
        return int(round(num * 1_000_000))

    raw_rp = re.search(r"rp\.?\s*(\d{1,2}(?:[.,]\d{3})+)", lower)
    if raw_rp:
        digits = re.sub(r"[.,]", "", raw_rp.group(1))
        return int(digits)

    return default_budget


def _extract_category_override(text: str, default_category: str) -> str:
    lower = text.lower()
    wants_laptop = any(
        k in lower
        for k in ("laptop", "notebook", "ultrabook", "macbook", "vivobook", "ideapad", "legion", "nitro", "zenbook")
    )
    wants_phone = any(
        k in lower
        for k in ("smartphone", "ponsel", "handphone", "iphone", "android", "galaxy", "redmi", "poco")
    ) or (bool(re.search(r"\bhp\b", lower)) and not any(h in lower for h in _HP_LAPTOP_HINTS))

    if wants_laptop and not wants_phone:
        return "Laptop"
    if wants_phone and not wants_laptop:
        return "Smartphone"
    if wants_laptop and wants_phone:
        return "Semua"
    return default_category


def _extract_scenario_override(text: str, default_scenario: str) -> str:
    lower = text.lower()
    if any(k in lower for k in ("gaming", "game", "fps", "valorant", "genshin")):
        return "Gaming"
    if any(k in lower for k in ("konten kreator", "creator", "youtube", "tiktok")):
        return "Konten Kreator"
    if any(k in lower for k in ("desain", "editing", "render", "blender", "photoshop", "premiere")):
        return "Desain/Editing"
    if any(k in lower for k in ("kuliah", "kantor", "kerja", "ngoding", "skripsi", "office")):
        return "Kuliah/Kantor"
    return default_scenario


def _extract_explicit_brands(text: str) -> list[str]:
    lower = text.lower()
    found = []
    for brand in _KNOWN_BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", lower):
            found.append(brand)
    # Treat "hp" as brand Hewlett-Packard only when laptop context is present.
    if re.search(r"\bhp\b", lower) and any(h in lower for h in _HP_LAPTOP_HINTS):
        found.append("hp")
    return found


def _extract_compare_targets(text: str) -> tuple[str, str] | None:
    cleaned = re.sub(
        r"^(?:tolong\s+)?(?:bandingkan|compare|perbandingan|pilih\s+mana)\s+",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    split_match = re.split(
        r"\s+(?:vs\.?|versus|dibanding(?:kan)?(?:\s+dengan)?|atau|sama)\s+",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split_match) == 2:
        left = split_match[0].strip(" ?.,!")
        right = re.split(
            r"(?:,|\bdan\s+jelaskan\b|\blalu\b|\bserta\b)",
            split_match[1],
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ?.,!")
        if left and right:
            return (left, right)
    return None


def route_intent(message: str, filter_state: FilterState) -> RoutedIntent:
    """Classify user intent automatically, prioritizing chat overrides and avoiding off-topic tool calls."""
    text = message.strip()
    lower = text.lower()

    effective_budget = _extract_budget_override(text, filter_state.budget)
    effective_category = _extract_category_override(text, filter_state.category)
    effective_scenario = _extract_scenario_override(text, filter_state.scenario)
    explicit_brands = _extract_explicit_brands(text)
    compare_targets = _extract_compare_targets(text)

    if _CASUAL_PATTERNS.match(text):
        return RoutedIntent(
            intent=IntentType.CASUAL_CHAT,
            effective_budget=effective_budget,
            effective_category=effective_category,
            effective_scenario=effective_scenario,
            explicit_brands=explicit_brands,
        )

    has_used_signal = any(k in lower for k in _USED_PRICE_KEYWORDS)
    has_glossary_signal = any(k in lower for k in _GLOSSARY_KEYWORDS)
    has_concept_vs = bool(
        re.search(
            r"\b(?:ips|oled|amoled|sata|nvme|ddr4|ddr5|lpddr5|tdp)\b.*\b(?:vs\.?|atau|dengan|sama|dan)\b.*\b(?:ips|oled|amoled|sata|nvme|ddr4|ddr5|lpddr5|tdp)\b",
            lower,
        )
    )
    has_explicit_compare_verb = any(
        k in lower for k in ("bandingkan", "compare", "head-to-head", "head to head")
    )
    has_device_compare = has_explicit_compare_verb or (
        bool(compare_targets) and (not has_concept_vs or len(explicit_brands) >= 1)
    )
    has_recommend_signal = (
        any(k in lower for k in _RECOMMEND_KEYWORDS)
        or bool(re.search(r"\bhp\b", lower))
        or bool(explicit_brands)
    )

    if filter_state.mode == "Cek Harga Bekas" and (has_used_signal or not has_recommend_signal):
        intent = IntentType.USED_PRICE_ML
    elif filter_state.mode == "Bandingkan" and has_device_compare:
        intent = IntentType.COMPARISON
    elif filter_state.mode in ("Glosarium", "Glosarium Hardware") and has_glossary_signal:
        intent = IntentType.GLOSSARY
    elif has_used_signal:
        intent = IntentType.USED_PRICE_ML
    elif has_device_compare:
        intent = IntentType.COMPARISON
    elif has_glossary_signal and (has_concept_vs or not has_recommend_signal):
        intent = IntentType.GLOSSARY
    elif has_recommend_signal:
        intent = IntentType.RECOMMENDATION
    else:
        # Off-topic or conversational message without gadget/hardware signals.
        intent = IntentType.CASUAL_CHAT

    return RoutedIntent(
        intent=intent,
        effective_budget=effective_budget,
        effective_category=effective_category,
        effective_scenario=effective_scenario,
        explicit_brands=explicit_brands,
        compare_targets=compare_targets if intent == IntentType.COMPARISON else None,
    )
