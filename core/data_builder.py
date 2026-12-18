import random
from pathlib import Path
import pandas as pd
import pymupdf

from core.config import DATA_RAW_DIR, HARDWARE_PDF_PATH


def generate_raw_datasets() -> tuple[Path, Path, Path]:
    """Generate realistic raw laptop, smartphone, and used-gadget CSVs for CRISP-DM cleaning."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    laptops = [
        # Budget / Entry (<= 8 Juta)
        ("LPT-001", "Laptop", "Acer", "Aspire Lite 14 AL14", "Intel Core i3-1215U", "Intel UHD Graphics", 8, "512 GB", "IPS", 14.0, 45.0, "1400 g", 15, 5999000, 2024),
        ("LPT-002", "Laptop", "Lenovo", "IdeaPad Slim 1 14AMN7", "AMD Ryzen 3 7320U", "AMD Radeon 610M", 8, "512 GB", "TN/IPS", 14.0, 42.0, "1380 g", 15, 5699000, 2023),
        ("LPT-003", "Laptop", "ASUS", "Vivobook Go 14 E1404FA", "AMD Ryzen 3 7320U", "AMD Radeon 610M", 8, "512 GB", "IPS", 14.0, 42.0, "1380 g", 15, 6299000, 2024),
        ("LPT-004", "Laptop", "HP", "14s-fq2002AU", "AMD Ryzen 5 5625U", "AMD Radeon Graphics", 8, "512 GB", "IPS", 14.0, 41.0, "1460 g", 15, 6999000, 2023),
        ("LPT-005", "Laptop", "Lenovo", "IdeaPad Slim 3 14IAH8", "Intel Core i5-12450H", "Intel UHD Graphics", 8, "512 GB", "IPS", 14.0, 47.0, "1370 g", 45, 7499000, 2024),
        ("LPT-006", "Laptop", "ASUS", "Vivobook 14 A1404ZA", "Intel Core i5-1235U", "Intel Iris Xe", 8, "512 GB", "IPS", 14.0, 42.0, "1400 g", 15, 7799000, 2023),
        ("LPT-007", "Laptop", "Acer", "Aspire 5 Slim A514-56P", "Intel Core i5-1335U", "Intel Iris Xe", 16, "512 GB", "IPS", 14.0, 50.0, "1480 g", 15, 8499000, 2024),
        ("LPT-008", "Laptop", "MSI", "Modern 14 C13M", "Intel Core i5-1335U", "Intel Iris Xe", 16, "512 GB", "IPS", 14.0, 39.3, "1400 g", 15, 8299000, 2024),
        # Midrange Kuliah/Kantor & Kreator Ringan (8.5 - 14 Juta)
        ("LPT-009", "Laptop", "Lenovo", "IdeaPad Slim 5 14ABR8", "AMD Ryzen 7 7730U", "AMD Radeon Vega 8", 16, "512 GB", "IPS", 14.0, 56.6, "1460 g", 15, 9699000, 2024),
        ("LPT-010", "Laptop", "ASUS", "Vivobook 14 OLED M1405YA", "AMD Ryzen 5 7530U", "AMD Radeon Graphics", 16, "512 GB", "OLED", 14.0, 50.0, "1600 g", 15, 9899000, 2024),
        ("LPT-011", "Laptop", "HP", "Pavilion Aero 13-be2001AU", "AMD Ryzen 5 7535U", "AMD Radeon 660M", 16, "512 GB", "IPS", 13.3, 43.0, "990 g", 28, 11499000, 2024),
        ("LPT-012", "Laptop", "ASUS", "Vivobook S 14 OLED S5406MA", "Intel Core Ultra 5 125H", "Intel Arc Graphics", 16, "1 TB", "OLED", 14.0, 75.0, "1300 g", 28, 13499000, 2024),
        ("LPT-013", "Laptop", "Lenovo", "Yoga Slim 7i 14IMH9", "Intel Core Ultra 5 125H", "Intel Arc Graphics", 16, "512 GB", "OLED", 14.0, 65.0, "1430 g", 28, 14999000, 2024),
        ("LPT-014", "Laptop", "Acer", "Swift Go 14 SFG14-73", "Intel Core Ultra 5 125H", "Intel Arc Graphics", 16, "512 GB", "OLED", 14.0, 65.0, "1320 g", 28, 12999000, 2024),
        ("LPT-015", "Laptop", "Dell", "Inspiron 14 5440", "Intel Core 5 120U", "Intel Graphics", 16, "512 GB", "IPS", 14.0, 54.0, "1560 g", 15, 11899000, 2024),
        ("LPT-016", "Laptop", "Apple", "MacBook Air 13 M1", "Apple M1", "Apple 7-core GPU", 8, "256 GB", "Retina", 13.3, 49.9, "1290 g", 15, 11999000, 2022),
        ("LPT-017", "Laptop", "Apple", "MacBook Air 13 M2", "Apple M2", "Apple 8-core GPU", 8, "256 GB", "Retina", 13.6, 52.6, "1240 g", 15, 14999000, 2023),
        ("LPT-018", "Laptop", "Apple", "MacBook Air 13 M3", "Apple M3", "Apple 10-core GPU", 16, "512 GB", "Retina", 13.6, 52.6, "1240 g", 15, 18999000, 2024),
        # Entry & Mid Gaming / Editing (9 - 18 Juta)
        ("LPT-019", "Laptop", "Acer", "Nitro V 15 ANV15-51", "Intel Core i5-13420H", "NVIDIA RTX 2050 4GB", 8, "512 GB", "IPS", 15.6, 57.0, "2110 g", 45, 9999000, 2024),
        ("LPT-020", "Laptop", "Lenovo", "LOQ 15IAX9", "Intel Core i5-12450HX", "NVIDIA RTX 2050 4GB", 12, "512 GB", "IPS", 15.6, 60.0, "2380 g", 55, 10899000, 2024),
        ("LPT-021", "Laptop", "ASUS", "TUF Gaming A15 FA506NF", "AMD Ryzen 5 7535HS", "NVIDIA RTX 2050 4GB", 16, "512 GB", "IPS", 15.6, 48.0, "2300 g", 45, 11499000, 2024),
        ("LPT-022", "Laptop", "HP", "Victus 15 fa1163TX", "Intel Core i5-13420H", "NVIDIA RTX 3050 6GB", 16, "512 GB", "IPS", 15.6, 70.0, "2290 g", 45, 12999000, 2024),
        ("LPT-023", "Laptop", "MSI", "Thin 15 B13UC", "Intel Core i5-13420H", "NVIDIA RTX 3050 4GB", 16, "512 GB", "IPS", 15.6, 52.4, "1860 g", 45, 11699000, 2024),
        ("LPT-024", "Laptop", "Lenovo", "LOQ 15IRX9", "Intel Core i7-13650HX", "NVIDIA RTX 4050 6GB", 16, "512 GB", "IPS", 15.6, 60.0, "2380 g", 55, 16499000, 2024),
        ("LPT-025", "Laptop", "ASUS", "TUF Gaming F15 FX507ZC4", "Intel Core i5-12500H", "NVIDIA RTX 3050 4GB", 16, "512 GB", "IPS", 15.6, 90.0, "2200 g", 45, 13499000, 2023),
        ("LPT-026", "Laptop", "Acer", "Nitro V 15 RTX 4050", "Intel Core i5-13420H", "NVIDIA RTX 4050 6GB", 16, "512 GB", "IPS", 15.6, 57.0, "2110 g", 45, 14699000, 2024),
        ("LPT-027", "Laptop", "ASUS", "ROG Zephyrus G14 GA402NJ", "AMD Ryzen 7 7735HS", "NVIDIA RTX 3050 6GB", 16, "512 GB", "IPS", 14.0, 76.0, "1650 g", 35, 19999000, 2023),
        ("LPT-028", "Laptop", "ASUS", "Zenbook 14 OLED UX3405MA", "Intel Core Ultra 7 155H", "Intel Arc Graphics", 16, "1 TB", "OLED", 14.0, 75.0, "1200 g", 28, 17999000, 2024),
        # High-End Creator & Gaming (19 - 32 Juta)
        ("LPT-029", "Laptop", "Lenovo", "Legion Slim 5 16ARP9", "AMD Ryzen 7 7435HS", "NVIDIA RTX 4060 8GB", 16, "1 TB", "IPS", 16.0, 80.0, "2300 g", 45, 21999000, 2024),
        ("LPT-030", "Laptop", "ASUS", "ROG Strix G16 G614JV", "Intel Core i7-13650HX", "NVIDIA RTX 4060 8GB", 16, "1 TB", "IPS", 16.0, 90.0, "2500 g", 55, 24999000, 2024),
        ("LPT-031", "Laptop", "Acer", "Predator Helios Neo 16", "Intel Core i7-14700HX", "NVIDIA RTX 4060 8GB", 16, "1 TB", "IPS", 16.0, 90.0, "2800 g", 55, 23999000, 2024),
        ("LPT-032", "Laptop", "Apple", "MacBook Pro 14 M3", "Apple M3", "Apple 10-core GPU", 16, "512 GB", "Retina", 14.2, 70.0, "1550 g", 28, 26999000, 2024),
        ("LPT-033", "Laptop", "ASUS", "ProArt PX13 HN7306", "AMD Ryzen AI 9 365", "NVIDIA RTX 4060 8GB", 24, "1 TB", "OLED", 13.3, 73.0, "1380 g", 45, 29999000, 2025),
        ("LPT-034", "Laptop", "Lenovo", "Legion Pro 5 16IRX9", "Intel Core i9-14900HX", "NVIDIA RTX 4070 8GB", 32, "1 TB", "IPS", 16.0, 80.0, "2500 g", 55, 31999000, 2024),
        ("LPT-035", "Laptop", "HP", "Envy x360 14-fc0008TU", "Intel Core Ultra 7 155U", "Intel Graphics", 16, "1 TB", "OLED", 14.0, 59.0, "1390 g", 15, 18499000, 2024),
        ("LPT-036", "Laptop", "ASUS", "Vivobook Pro 15 OLED N6506MV", "Intel Core Ultra 7 155H", "NVIDIA RTX 4060 8GB", 16, "1 TB", "OLED", 15.6, 75.0, "1800 g", 45, 22999000, 2024),
    ]

    smartphones = [
        ("SMP-001", "Smartphone", "Xiaomi", "Redmi Note 13", "Snapdragon 685", "Adreno 610", 8, "256 GB", "AMOLED", 6.67, 5000.0, "188 g", 5, 2399000, 2024),
        ("SMP-002", "Smartphone", "Samsung", "Galaxy A15 5G", "MediaTek Dimensity 6100+", "Mali-G57 MC2", 8, "256 GB", "AMOLED", 6.5, 5000.0, "200 g", 5, 3299000, 2024),
        ("SMP-003", "Smartphone", "POCO", "M6 Pro", "MediaTek Helio G99-Ultra", "Mali-G57 MC2", 8, "256 GB", "AMOLED", 6.67, 5000.0, "179 g", 5, 2799000, 2024),
        ("SMP-004", "Smartphone", "Xiaomi", "Redmi Note 13 Pro 5G", "Snapdragon 7s Gen 2", "Adreno 710", 8, "256 GB", "AMOLED", 6.67, 5100.0, "187 g", 6, 4399000, 2024),
        ("SMP-005", "Smartphone", "POCO", "X6 Pro 5G", "MediaTek Dimensity 8300-Ultra", "Mali-G615 MC6", 12, "512 GB", "AMOLED", 6.67, 5000.0, "186 g", 8, 4999000, 2024),
        ("SMP-006", "Smartphone", "Samsung", "Galaxy A35 5G", "Exynos 1380", "Mali-G68 MP5", 8, "256 GB", "AMOLED", 6.6, 5000.0, "209 g", 6, 4699000, 2024),
        ("SMP-007", "Smartphone", "Samsung", "Galaxy A55 5G", "Exynos 1480", "Xclipse 530", 8, "256 GB", "AMOLED", 6.6, 5000.0, "213 g", 7, 5999000, 2024),
        ("SMP-008", "Smartphone", "OPPO", "Reno 12 5G", "MediaTek Dimensity 7300-Energy", "Mali-G615 MC2", 12, "256 GB", "AMOLED", 6.7, 5000.0, "177 g", 6, 6999000, 2024),
        ("SMP-009", "Smartphone", "Vivo", "V40 5G", "Snapdragon 7 Gen 3", "Adreno 720", 12, "256 GB", "AMOLED", 6.78, 5500.0, "190 g", 7, 6999000, 2024),
        ("SMP-010", "Smartphone", "POCO", "F6", "Snapdragon 8s Gen 3", "Adreno 735", 12, "512 GB", "AMOLED", 6.67, 5000.0, "179 g", 9, 5499000, 2024),
        ("SMP-011", "Smartphone", "Xiaomi", "14T", "MediaTek Dimensity 8300-Ultra", "Mali-G615 MC6", 12, "512 GB", "AMOLED", 6.67, 5000.0, "195 g", 8, 6999000, 2024),
        ("SMP-012", "Smartphone", "Xiaomi", "14T Pro", "MediaTek Dimensity 9300+", "Immortalis-G720", 12, "512 GB", "AMOLED", 6.67, 5000.0, "209 g", 10, 8999000, 2024),
        ("SMP-013", "Smartphone", "Samsung", "Galaxy S24 FE", "Exynos 2400e", "Xclipse 940", 8, "256 GB", "AMOLED", 6.7, 4700.0, "213 g", 9, 9999000, 2024),
        ("SMP-014", "Smartphone", "Apple", "iPhone 13", "Apple A15 Bionic", "Apple 4-core GPU", 4, "128 GB", "OLED", 6.1, 3240.0, "174 g", 7, 9499000, 2022),
        ("SMP-015", "Smartphone", "Apple", "iPhone 14", "Apple A15 Bionic", "Apple 5-core GPU", 6, "128 GB", "OLED", 6.1, 3279.0, "172 g", 7, 11499000, 2023),
        ("SMP-016", "Smartphone", "Apple", "iPhone 15", "Apple A16 Bionic", "Apple 5-core GPU", 6, "128 GB", "OLED", 6.1, 3349.0, "171 g", 8, 13499000, 2024),
        ("SMP-017", "Smartphone", "Apple", "iPhone 15 Pro", "Apple A17 Pro", "Apple 6-core GPU", 8, "256 GB", "OLED", 6.1, 3274.0, "187 g", 10, 18999000, 2024),
        ("SMP-018", "Smartphone", "Apple", "iPhone 16 Pro", "Apple A18 Pro", "Apple 6-core GPU", 8, "256 GB", "OLED", 6.3, 3582.0, "199 g", 10, 20999000, 2025),
        ("SMP-019", "Smartphone", "Samsung", "Galaxy S24", "Exynos 2400", "Xclipse 940", 8, "256 GB", "AMOLED", 6.2, 4000.0, "167 g", 9, 13499000, 2024),
        ("SMP-020", "Smartphone", "Samsung", "Galaxy S24 Ultra", "Snapdragon 8 Gen 3", "Adreno 750", 12, "512 GB", "AMOLED", 6.8, 5000.0, "232 g", 11, 21999000, 2024),
        ("SMP-021", "Smartphone", "Xiaomi", "14", "Snapdragon 8 Gen 3", "Adreno 750", 12, "256 GB", "OLED", 6.36, 4610.0, "193 g", 10, 11999000, 2024),
        ("SMP-022", "Smartphone", "ASUS", "ROG Phone 8", "Snapdragon 8 Gen 3", "Adreno 750", 12, "256 GB", "AMOLED", 6.78, 5500.0, "225 g", 12, 10999000, 2024),
        ("SMP-023", "Smartphone", "ASUS", "Zenfone 10", "Snapdragon 8 Gen 2", "Adreno 740", 8, "128 GB", "AMOLED", 5.9, 4300.0, "172 g", 9, 8999000, 2023),
        ("SMP-024", "Smartphone", "OPPO", "Find X8", "MediaTek Dimensity 9400", "Immortalis-G925", 12, "256 GB", "AMOLED", 6.59, 5630.0, "193 g", 10, 13999000, 2025),
        ("SMP-025", "Smartphone", "Vivo", "X200", "MediaTek Dimensity 9400", "Immortalis-G925", 12, "256 GB", "AMOLED", 6.67, 5800.0, "197 g", 10, 12999000, 2025),
        ("SMP-026", "Smartphone", "Samsung", "Galaxy Z Flip 6", "Snapdragon 8 Gen 3", "Adreno 750", 12, "256 GB", "AMOLED", 6.7, 4000.0, "187 g", 9, 17499000, 2024),
    ]

    cols = [
        "device_id", "category", "brand", "model_name", "cpu", "gpu",
        "ram_gb", "storage_raw", "display_type", "screen_inch",
        "battery_mah_or_wh", "weight_raw", "tdp_watt", "price_idr", "release_year",
    ]
    laptops_df = pd.DataFrame(laptops, columns=cols)
    smartphones_df = pd.DataFrame(smartphones, columns=cols)

    laptops_path = DATA_RAW_DIR / "laptops_raw.csv"
    smartphones_path = DATA_RAW_DIR / "smartphones_raw.csv"
    laptops_df.to_csv(laptops_path, index=False)
    smartphones_df.to_csv(smartphones_path, index=False)

    # Generate realistic used gadget pricing data with controlled market variance
    rng = random.Random(42)
    used_rows = []
    brand_retention = {
        "Apple": 1.14,
        "ASUS": 1.00,
        "Lenovo": 0.99,
        "Samsung": 1.02,
        "HP": 0.96,
        "Acer": 0.94,
        "MSI": 0.97,
        "Dell": 0.98,
        "Xiaomi": 0.92,
        "POCO": 0.90,
        "OPPO": 0.93,
        "Vivo": 0.93,
    }
    cond_mult = {"Mulus": 1.00, "Baik": 0.91, "Lecet Pemakaian": 0.81}

    base_catalog = [
        # category, brand, release_year, ram_gb, storage_gb, cpu_tier, base_new_price
        ("Laptop", "ASUS", 2022, 8, 512, 2, 7_500_000),
        ("Laptop", "ASUS", 2023, 8, 512, 3, 8_200_000),
        ("Laptop", "ASUS", 2024, 16, 512, 4, 12_500_000),
        ("Laptop", "ASUS", 2024, 16, 1024, 5, 22_000_000),
        ("Laptop", "Lenovo", 2022, 8, 512, 2, 7_200_000),
        ("Laptop", "Lenovo", 2023, 16, 512, 3, 9_800_000),
        ("Laptop", "Lenovo", 2024, 16, 512, 4, 15_500_000),
        ("Laptop", "Lenovo", 2024, 32, 1024, 5, 29_000_000),
        ("Laptop", "Acer", 2022, 8, 512, 2, 6_800_000),
        ("Laptop", "Acer", 2023, 16, 512, 3, 9_500_000),
        ("Laptop", "Acer", 2024, 16, 512, 4, 14_200_000),
        ("Laptop", "HP", 2023, 8, 512, 3, 7_800_000),
        ("Laptop", "HP", 2024, 16, 512, 4, 12_800_000),
        ("Laptop", "MSI", 2023, 16, 512, 3, 11_200_000),
        ("Laptop", "MSI", 2024, 16, 1024, 4, 15_800_000),
        ("Laptop", "Apple", 2022, 8, 256, 3, 12_500_000),
        ("Laptop", "Apple", 2023, 8, 256, 4, 15_000_000),
        ("Laptop", "Apple", 2024, 16, 512, 5, 21_500_000),
        ("Smartphone", "Apple", 2022, 4, 128, 3, 10_000_000),
        ("Smartphone", "Apple", 2023, 6, 128, 4, 12_000_000),
        ("Smartphone", "Apple", 2024, 8, 256, 5, 18_500_000),
        ("Smartphone", "Samsung", 2022, 8, 256, 3, 7_500_000),
        ("Smartphone", "Samsung", 2023, 8, 256, 4, 11_000_000),
        ("Smartphone", "Samsung", 2024, 8, 256, 3, 5_800_000),
        ("Smartphone", "Samsung", 2024, 12, 512, 5, 20_500_000),
        ("Smartphone", "Xiaomi", 2023, 8, 256, 3, 4_500_000),
        ("Smartphone", "Xiaomi", 2024, 12, 512, 4, 7_500_000),
        ("Smartphone", "POCO", 2024, 12, 512, 4, 5_300_000),
        ("Smartphone", "OPPO", 2024, 12, 256, 3, 6_800_000),
        ("Smartphone", "Vivo", 2024, 12, 256, 3, 6_800_000),
    ]

    for cat, brand, year, ram, storage, tier, base_price in base_catalog:
        for _ in range(10):
            cond = rng.choices(["Mulus", "Baik", "Lecet Pemakaian"], weights=[0.4, 0.4, 0.2])[0]
            age = 2026 - year
            bat = rng.randint(max(65, 96 - age * 6), min(100, 99 - age * 2))
            age_factor = max(0.44, 0.88 - age * 0.095)
            bat_factor = 0.85 + 0.15 * (bat / 100.0)
            retention = brand_retention.get(brand, 0.95)
            noise = rng.uniform(0.95, 1.05)
            price = base_price * age_factor * cond_mult[cond] * bat_factor * retention * noise
            price_rounded = max(1_000_000, int(round(price / 50_000) * 50_000))
            used_rows.append(
                {
                    "category": cat,
                    "brand": brand,
                    "release_year": year,
                    "ram_gb": ram,
                    "storage_gb": storage,
                    "cpu_tier": tier,
                    "condition": cond,
                    "battery_health": bat,
                    "used_price_idr": price_rounded,
                }
            )

    # Inject a few intentional duplicates and extreme outliers for notebook cleaning demo.
    used_rows.extend(used_rows[:4])
    used_rows.append(
        {
            "category": "Laptop",
            "brand": "ASUS",
            "release_year": 2022,
            "ram_gb": 8,
            "storage_gb": 512,
            "cpu_tier": 2,
            "condition": "Baik",
            "battery_health": 80,
            "used_price_idr": 95_000_000,
        }
    )
    used_rows.append(
        {
            "category": "Smartphone",
            "brand": "Apple",
            "release_year": 2023,
            "ram_gb": 6,
            "storage_gb": 128,
            "cpu_tier": 4,
            "condition": "Mulus",
            "battery_health": 92,
            "used_price_idr": 150_000,
        }
    )

    used_path = DATA_RAW_DIR / "used_gadgets_raw.csv"
    pd.DataFrame(used_rows).to_csv(used_path, index=False)
    return laptops_path, smartphones_path, used_path


def generate_hardware_pdf() -> Path:
    """Create a native text PDF hardware glossary for FAISS RAG retrieval."""
    HARDWARE_PDF_PATH.parent.mkdir(parents=True, exist_ok=True)

    sections = [
        (
            "PANDUAN HARDWARE & GLOSARIUM TEKNIS SPEKCERDAS AI",
            """Dokumen referensi resmi SpekCerdas AI ini merangkum konsep arsitektur prosesor, TDP, GPU, teknologi layar, memori RAM, penyimpanan SSD, dan panduan evaluasi gadget bekas agar pengguna memahami spesifikasi sebelum membeli perangkat.

BAB 1: ARSITEKTUR CPU, CHIPSET, DAN CPU TIER
CPU (Central Processing Unit) adalah otak pemrosesan utama pada laptop maupun smartphone (sering terintegrasi dalam SoC atau System-on-Chip pada ponsel dan Apple Silicon).

1.1 Klasifikasi Prosesor Laptop
- Entry / Hemat Daya (CPU Tier 1-2): Intel Core i3 generasi 12/13, AMD Ryzen 3 7320U. Cocok untuk browsing, dokumen Office, kuliah daring, dan streaming ringan.
- Mainstream / Produktivitas (CPU Tier 3): Intel Core i5 seri U/P/H generasi 12-13, AMD Ryzen 5 seri 7000, Apple M1. Optimal untuk multitasking berat, coding, analisis data menengah, dan desain grafis ringan.
- Performa Tinggi / Kreator & Gaming (CPU Tier 4): Intel Core Ultra 5/7 seri H, AMD Ryzen 7 seri HS/U, Apple M2/M3, Intel Core i7 seri H/HX. Mampu menjalankan kompilasi proyek besar, editing video 4K, dan game modern.
- Workstation / Flagship (CPU Tier 5): Intel Core i9 seri HX, AMD Ryzen AI 9 / Ryzen 9. Ditujukan untuk rendering 3D, simulasi machine learning lokal, dan beban kerja profesional berkelanjutan.

1.2 Chipset Smartphone (SoC)
Pada smartphone, performa CPU, GPU, ISP (kamera), dan NPU (AI) digabung dalam satu SoC:
- Kelas Entry (Tier 2): Snapdragon 685, Dimensity 6100+, Helio G99. Efisien baterai untuk media sosial dan tugas harian.
- Kelas Midrange (Tier 3-4): Snapdragon 7s Gen 2, Snapdragon 7 Gen 3, Exynos 1380/1480, Dimensity 7300/8300-Ultra, Apple A15. Kuat untuk fotografi komputasional, editing video seluler, dan game kompetitif 60-90 fps.
- Kelas Flagship (Tier 4-5): Snapdragon 8 Gen 2/3, Snapdragon 8s Gen 3, Dimensity 9300+/9400, Exynos 2400, Apple A16/A17 Pro/A18 Pro. Memberikan skor single-core tinggi dan efisiensi termal unggul.""",
        ),
        (
            "BAB 2: TDP (THERMAL DESIGN POWER) DAN MANAJEMEN TERMAL",
            """TDP (Thermal Design Power) diukur dalam satuan Watt (W) dan menunjukkan batas daya panas rata-rata yang dihasilkan prosesor saat bekerja pada beban tinggi serta kapasitas sistem pendinginan yang dibutuhkan laptop.

2.1 Perbandingan Kelas TDP pada Laptop
- TDP 15W (Seri U / Ultrabook): Dirancang untuk efisiensi daya maksimal, bodi tipis ringan, dan daya tahan baterai panjang (8-12 jam). Cocok untuk mahasiswa dan pekerja mobilitas tinggi (skenario Kuliah/Kantor).
- TDP 28W - 35W (Seri P / Core Ultra H Thin-and-Light): Titik seimbang antara portabilitas dan tenaga komputasi. Cocok untuk kreator konten mobile, pemrograman, dan editing foto/video ringan tanpa kipas yang terlalu bising.
- TDP 45W - 55W+ (Seri H / HX Gaming & Creator): Memberikan daya berkelanjutan tinggi agar clock speed CPU tetap stabil saat rendering 3D, ekspor video panjang, atau bermain game berat. Laptop 45W+ umumnya lebih tebal, lebih berat, memiliki dua kipas pendingin, dan lebih bergantung pada adaptor listrik saat beban penuh.

2.2 Dampak Termal (Thermal Throttling)
Jika sistem pendinginan tidak mampu membuang panas sesuai TDP prosesor, CPU akan otomatis menurunkan kecepatan clock (thermal throttling) demi mencegah kerusakan. Oleh karena itu, laptop tipis 15W tidak cocok dipaksa untuk rendering berjam-jam dibandingkan laptop 45W berpendingin ganda.""",
        ),
        (
            "BAB 3: GPU TERINTEGRASI VS GPU DISKRIT",
            """GPU (Graphics Processing Unit) bertanggung jawab atas pemrosesan grafis, percepatan rendering video, desain 3D, gaming, serta komputasi paralel AI.

3.1 Integrated GPU (iGPU) - GPU Tier 1-2
iGPU menyatu dalam chip CPU dan berbagi memori RAM sistem (contoh: Intel UHD, Intel Iris Xe, Intel Arc terintegrasi, AMD Radeon 610M/660M/780M, Apple M-series GPU). Keunggulannya adalah konsumsi daya rendah, harga lebih terjangkau, dan bobot laptop tetap ringan. Intel Arc dan Apple M-series modern sudah memadai untuk editing video 1080p-4K ringan dan game e-sports.

3.2 Discrete GPU (dGPU) - GPU Tier 3-5
dGPU memiliki chip grafis dan memori VRAM khusus (GDDR6) terpisah dari RAM utama:
- Entry Gaming / Creator (Tier 3): NVIDIA GeForce RTX 2050 4GB, RTX 3050 4GB/6GB. Ideal untuk game 1080p setting menengah dan percepatan hardware encoding video.
- Midrange Gaming / Desain 3D (Tier 4): NVIDIA GeForce RTX 4050 6GB, RTX 4060 8GB. Mendukung DLSS 3 Frame Generation, ray tracing, rendering Blender, serta pelatihan model deep learning kecil-menengah.
- High-End (Tier 5): NVIDIA GeForce RTX 4070 8GB ke atas. Untuk grafis QHD/4K framerate tinggi dan beban kerja studio profesional.""",
        ),
        (
            "BAB 4: TEKNOLOGI LAYAR (IPS VS OLED VS AMOLED, REFRESH RATE, SRGB)",
            """Kualitas layar sangat menentukan kenyamanan mata untuk kuliah, keakuratan warna untuk desain, dan kelancaran visual untuk gaming.

4.1 Perbandingan Panel IPS, OLED, dan AMOLED
- IPS (In-Plane Switching): Panel LCD dengan sudut pandang luas hingga 178 derajat dan harga ekonomis. Warna hitam terlihat sedikit abu-abu gelap karena memakai lampu latar (backlight), namun bebas risiko burn-in dan awet untuk penggunaan teks statis jangka panjang.
- OLED (Organic Light-Emitting Diode): Setiap piksel memancarkan cahaya sendiri sehingga piksel hitam bisa mati total. Hasilnya adalah rasio kontras tak terbatas, warna sangat hidup, cakupan 100% DCI-P3, dan waktu respons sangat cepat (< 1 ms). Sangat unggul untuk desainer grafis, editor video, dan menonton film. Catatan: hindari menampilkan elemen statis dengan kecerahan 100% terus-menerus untuk mencegah burn-in.
- AMOLED (Active-Matrix OLED): Varian OLED dengan matriks aktif yang umum dipakai pada smartphone modern. Memberikan efisiensi daya tinggi saat memakai dark mode serta mendukung refresh rate adaptif 120Hz.

4.2 Refresh Rate & Akurasi Warna
- Refresh Rate: 60Hz standar kantor; 90Hz-120Hz membuat scrolling dan animasi jauh lebih mulus; 144Hz-165Hz krusial untuk game kompetitif FPS/MOBA.
- Akurasi Warna: Panel 45% NTSC (~62% sRGB) cukup untuk dokumen/koding, tetapi tampak pudar untuk desain. Untuk desain profesional dan editing warna, pilih layar minimal 100% sRGB atau 100% DCI-P3.""",
        ),
        (
            "BAB 5: MEMORI RAM (DDR4 VS DDR5 VS LPDDR5) & SSD (SATA VS NVME)",
            """5.1 Perbandingan Jenis RAM
- DDR4 (SO-DIMM): Umum pada laptop budget dan generasi lama, kecepatan 3200 MT/s. Masih memadai untuk tugas kuliah/kantor dan umumnya mudah di-upgrade.
- DDR5 (SO-DIMM): Standar laptop modern kelas menengah-atas, kecepatan mulai 4800-5600 MT/s dengan bandwidth lebih tinggi untuk prosesor multicore dan iGPU.
- LPDDR5 / LPDDR5X: RAM hemat daya yang disolder permanen ke motherboard (sangat umum pada ultrabook tipis, MacBook, dan smartphone). Kecepatannya sangat tinggi (6400+ MT/s) dan hemat baterai, tetapi kapasitasnya tidak bisa di-upgrade setelah pembelian. Karena itu, pilih minimal 16 GB bila membeli laptop RAM soldered untuk pemakaian jangka panjang.

5.2 Perbandingan SSD SATA vs NVMe PCIe
- SSD SATA (kecepatan baca/tulis ~500-550 MB/s): Jauh lebih cepat daripada HDD mekanik, cukup untuk sistem operasi ringan.
- SSD NVMe PCIe Gen 3 (~2.000-3.500 MB/s) & Gen 4 (~4.000-7.000 MB/s): Terhubung langsung ke jalur PCIe sehingga booting sistem, loading proyek dataset besar, dan transfer file video berjalan beberapa kali lipat lebih cepat daripada SATA.""",
        ),
        (
            "BAB 6: PANDUAN EVALUASI HARGA WAJAR & KONDISI GADGET BEKAS",
            """Membeli gadget bekas membutuhkan pemeriksaan teknis yang objektif terhadap depresiasi usia, kondisi fisik, dan kesehatan baterai.

6.1 Faktor Penentu Harga Pasar Bekas
1. Usia Perangkat (device_age): Gadget umumnya mengalami depresiasi 12-20% pada tahun pertama dan melandai sekitar 8-12% per tahun berikutnya, dengan merek seperti Apple memiliki retensi nilai lebih tinggi.
2. Kesehatan Baterai (battery_health):
   - 90% - 100%: Kondisi prima, performa puncak terjaga.
   - 80% - 89%: Layak pakai normal untuk pemakaian harian.
   - Di bawah 80%: Mulai terasa penurunan daya tahan baterai dan berisiko membutuhkan biaya penggantian baterai dalam waktu dekat.
3. Kondisi Fisik:
   - Mulus: Hampir tanpa goresan, layar bersih tanpa dead pixel/shadow, seluruh port dan tombol berfungsi 100%.
   - Baik: Ada tanda pemakaian wajar tipis di bodi, fungsi hardware dan layar tetap normal.
   - Lecet Pemakaian: Terdapat baret/dent terlihat, wajib cek ulang fungsi engsel, layar, speaker, dan port pengisian daya.

6.2 Interpretasi Status Kewajaran Harga SpekCerdas AI
- Di Bawah Pasar (< 90% harga prediksi ML): Penawaran murah; sangat menarik tetapi wajib cek fisik menyeluruh (keaslian komponen, riwayat servis, akun terkunci/iCloud, dan kondisi layar).
- Harga Wajar (90% - 110% harga prediksi ML): Sesuai nilai pasar wajar untuk spesifikasi, usia, dan kondisi tersebut.
- Di Atas Pasar (> 110% harga prediksi ML): Terlalu mahal dibanding unit bekas setara; disarankan menawar atau mencari unit lain.""",
        ),
    ]

    doc = pymupdf.open()
    margin_x = 50
    margin_y = 54
    page_w, page_h = 595, 842  # A4 portrait

    for title, body in sections:
        page = doc.new_page(width=page_w, height=page_h)
        title_rect = pymupdf.Rect(margin_x, margin_y, page_w - margin_x, margin_y + 42)
        page.insert_textbox(
            title_rect,
            title,
            fontsize=14,
            fontname="helv",
            color=(0.05, 0.25, 0.45),
        )
        body_rect = pymupdf.Rect(
            margin_x, margin_y + 44, page_w - margin_x, page_h - margin_y
        )
        page.insert_textbox(
            body_rect,
            body.strip(),
            fontsize=10.5,
            fontname="helv",
            color=(0.1, 0.1, 0.12),
            lineheight=1.35,
        )

    doc.save(HARDWARE_PDF_PATH)
    doc.close()
    return HARDWARE_PDF_PATH
