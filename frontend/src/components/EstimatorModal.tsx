import { useEffect, useState } from "react";
import { Calculator, X } from "lucide-react";
import { formatIdr } from "../lib/api";
import type {
  ConditionOption,
  DeviceCategory,
  EstimateUsedRequest,
} from "../types";

interface EstimatorModalProps {
  open: boolean;
  isSubmitting: boolean;
  onClose: () => void;
  onSubmit: (payload: EstimateUsedRequest) => void;
}

const BRANDS = [
  "ASUS",
  "Apple",
  "Lenovo",
  "Acer",
  "HP",
  "Dell",
  "MSI",
  "Samsung",
  "Xiaomi",
  "POCO",
  "OPPO",
  "Vivo",
];

const YEARS = [2025, 2024, 2023, 2022, 2021, 2020, 2019];
const RAM_OPTIONS = [4, 6, 8, 12, 16, 24, 32];
const STORAGE_OPTIONS = [128, 256, 512, 1024];
const CONDITIONS: ConditionOption[] = ["Mulus", "Baik", "Lecet Pemakaian"];

export function EstimatorModal({
  open,
  isSubmitting,
  onClose,
  onSubmit,
}: EstimatorModalProps) {
  const [category, setCategory] = useState<DeviceCategory>("Laptop");
  const [brand, setBrand] = useState("Apple");
  const [modelName, setModelName] = useState("");
  const [releaseYear, setReleaseYear] = useState(2023);
  const [ramGb, setRamGb] = useState(8);
  const [storageGb, setStorageGb] = useState(256);
  const [condition, setCondition] = useState<ConditionOption>("Mulus");
  const [batteryHealth, setBatteryHealth] = useState(90);
  const [offeredPriceRaw, setOfferedPriceRaw] = useState("10500000");
  const [validationError, setValidationError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setValidationError(null);
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  if (!open) return null;

  const numericOfferedPrice = Number(offeredPriceRaw.replace(/[^\d]/g, "")) || 0;

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const cleanedModel = modelName.trim();
    if (!cleanedModel) {
      setValidationError("Masukkan nama model perangkat, misalnya MacBook Air M2.");
      return;
    }
    if (numericOfferedPrice <= 0) {
      setValidationError("Masukkan harga tawaran penjual dalam Rupiah yang valid.");
      return;
    }

    setValidationError(null);
    onSubmit({
      category,
      brand,
      model_name: cleanedModel,
      release_year: releaseYear,
      ram_gb: ramGb,
      storage_gb: storageGb,
      condition,
      battery_health: batteryHealth,
      offered_price_idr: numericOfferedPrice,
    });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 sm:p-5"
      role="dialog"
      aria-modal="true"
      aria-labelledby="estimator-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[92dvh] w-full max-w-xl flex-col overflow-hidden rounded-3xl border border-white/[0.1] bg-[#1E1F20] shadow-2xl">
        <header className="flex items-center justify-between border-b border-white/[0.08] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <Calculator className="h-4 w-4 text-[#A8C7FA]" aria-hidden="true" />
            <div>
              <h2
                id="estimator-modal-title"
                className="text-base font-semibold text-[#E3E3E3]"
              >
                Cek Harga Bekas (ML)
              </h2>
              <p className="text-xs text-[#9AA0A6]">
                Prediksi harga pasar wajar berbasis regresi RandomForest
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Tutup kalkulator harga bekas"
            className="flex h-10 w-10 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <form
          onSubmit={handleFormSubmit}
          className="flex-1 space-y-4 overflow-y-auto px-5 py-5"
        >
          <div>
            <span className="mb-2 block text-xs font-medium text-[#C4C7C5]">
              Kategori Perangkat
            </span>
            <div className="grid grid-cols-2 gap-2">
              {(["Laptop", "Smartphone"] as DeviceCategory[]).map((item) => {
                const selected = category === item;
                return (
                  <button
                    key={item}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setCategory(item)}
                    className={`min-h-[44px] rounded-xl border text-sm font-medium transition ${
                      selected
                        ? "border-[#A8C7FA]/55 bg-[#004A77]/50 text-[#C2E7FF]"
                        : "border-white/[0.1] bg-[#252628] text-[#C4C7C5] hover:border-white/[0.2] hover:text-[#E3E3E3]"
                    }`}
                  >
                    {item}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label
                htmlFor="est-brand"
                className="mb-1.5 block text-xs font-medium text-[#C4C7C5]"
              >
                Merek
              </label>
              <select
                id="est-brand"
                value={brand}
                onChange={(e) => setBrand(e.target.value)}
                className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-3 text-sm text-[#E3E3E3]"
              >
                {BRANDS.map((b) => (
                  <option key={b} value={b} className="bg-[#1E1F20] text-[#E3E3E3]">
                    {b}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="est-model"
                className="mb-1.5 block text-xs font-medium text-[#C4C7C5]"
              >
                Nama Model
              </label>
              <input
                id="est-model"
                type="text"
                value={modelName}
                onChange={(e) => {
                  setModelName(e.target.value);
                  if (validationError) setValidationError(null);
                }}
                placeholder="Contoh: MacBook Air M2"
                className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-3 text-sm text-[#E3E3E3] placeholder:text-[#9AA0A6]"
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label
                htmlFor="est-year"
                className="mb-1.5 block text-xs font-medium text-[#C4C7C5]"
              >
                Tahun Rilis
              </label>
              <select
                id="est-year"
                value={releaseYear}
                onChange={(e) => setReleaseYear(Number(e.target.value))}
                className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-2.5 font-mono text-sm text-[#E3E3E3]"
              >
                {YEARS.map((y) => (
                  <option key={y} value={y} className="bg-[#1E1F20] text-[#E3E3E3]">
                    {y}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="est-ram"
                className="mb-1.5 block text-xs font-medium text-[#C4C7C5]"
              >
                RAM (GB)
              </label>
              <select
                id="est-ram"
                value={ramGb}
                onChange={(e) => setRamGb(Number(e.target.value))}
                className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-2.5 font-mono text-sm text-[#E3E3E3]"
              >
                {RAM_OPTIONS.map((r) => (
                  <option key={r} value={r} className="bg-[#1E1F20] text-[#E3E3E3]">
                    {r} GB
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="est-storage"
                className="mb-1.5 block text-xs font-medium text-[#C4C7C5]"
              >
                Storage (GB)
              </label>
              <select
                id="est-storage"
                value={storageGb}
                onChange={(e) => setStorageGb(Number(e.target.value))}
                className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-2.5 font-mono text-sm text-[#E3E3E3]"
              >
                {STORAGE_OPTIONS.map((s) => (
                  <option key={s} value={s} className="bg-[#1E1F20] text-[#E3E3E3]">
                    {s >= 1024 ? "1 TB" : `${s} GB`}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <span className="mb-2 block text-xs font-medium text-[#C4C7C5]">
              Kondisi Fisik
            </span>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {CONDITIONS.map((item) => {
                const selected = condition === item;
                return (
                  <button
                    key={item}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setCondition(item)}
                    className={`min-h-[44px] rounded-xl border px-3 py-2 text-xs font-medium transition ${
                      selected
                        ? "border-[#A8C7FA]/55 bg-[#004A77]/50 text-[#C2E7FF]"
                        : "border-white/[0.1] bg-[#252628] text-[#C4C7C5] hover:border-white/[0.2] hover:text-[#E3E3E3]"
                    }`}
                  >
                    {item}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <label htmlFor="est-battery" className="font-medium text-[#C4C7C5]">
                Kesehatan Baterai
              </label>
              <span className="font-mono text-sm font-semibold text-[#A8C7FA]">
                {batteryHealth}%
              </span>
            </div>
            <input
              id="est-battery"
              type="range"
              min={50}
              max={100}
              step={1}
              value={batteryHealth}
              onChange={(e) => setBatteryHealth(Number(e.target.value))}
              className="range-gemini w-full"
            />
            <div className="mt-1 flex justify-between font-mono text-[11px] text-[#9AA0A6]">
              <span>50%</span>
              <span>75%</span>
              <span>100%</span>
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
              <label htmlFor="est-price" className="font-medium text-[#C4C7C5]">
                Harga Tawaran Penjual (IDR)
              </label>
              <span className="font-mono font-semibold text-[#A8C7FA]">
                {formatIdr(numericOfferedPrice)}
              </span>
            </div>
            <input
              id="est-price"
              type="text"
              inputMode="numeric"
              value={offeredPriceRaw}
              onChange={(e) => {
                const digitsOnly = e.target.value.replace(/[^\d]/g, "");
                setOfferedPriceRaw(digitsOnly);
                if (validationError) setValidationError(null);
              }}
              placeholder="10500000"
              className="min-h-[44px] w-full rounded-xl border border-white/[0.12] bg-[#252628] px-3 font-mono text-sm text-[#E3E3E3] placeholder:text-[#9AA0A6]"
            />
          </div>

          {validationError && (
            <p
              role="alert"
              className="rounded-xl border border-rose-400/40 bg-rose-950/35 px-3.5 py-2.5 text-xs font-medium text-rose-200"
            >
              {validationError}
            </p>
          )}

          <div className="flex items-center justify-end gap-2.5 border-t border-white/[0.08] pt-4">
            <button
              type="button"
              onClick={onClose}
              className="min-h-[44px] rounded-full border border-white/[0.12] bg-[#252628] px-4 py-2 text-xs font-medium text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
            >
              Batal
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="min-h-[44px] rounded-full bg-[#A8C7FA] px-5 py-2 text-sm font-semibold text-[#062E6F] transition hover:bg-[#C2E7FF] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isSubmitting ? "Menghitung..." : "Hitung Estimasi ML"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
