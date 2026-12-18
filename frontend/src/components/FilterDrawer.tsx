import { useEffect, useState } from "react";
import { RotateCcw, SlidersHorizontal, X } from "lucide-react";
import {
  DEFAULT_FILTERS,
  formatIdr,
  getCatalogSummary,
} from "../lib/api";
import type {
  CatalogSummaryResponse,
  CategoryFilter,
  FilterState,
  ScenarioOption,
} from "../types";

interface FilterDrawerProps {
  open: boolean;
  filters: FilterState;
  onClose: () => void;
  onApply: (next: FilterState) => void;
}

const BUDGET_PRESETS = [
  { label: "Rp 5 Jt", value: 5_000_000 },
  { label: "Rp 10 Jt", value: 10_000_000 },
  { label: "Rp 15 Jt", value: 15_000_000 },
  { label: "Rp 20 Jt", value: 20_000_000 },
  { label: "Rp 32 Jt", value: 32_000_000 },
];

const SCENARIOS: ScenarioOption[] = [
  "Kuliah/Kantor",
  "Desain/Editing",
  "Konten Kreator",
  "Gaming",
];

const CATEGORIES: CategoryFilter[] = ["Semua", "Laptop", "Smartphone"];

export function FilterDrawer({
  open,
  filters,
  onClose,
  onApply,
}: FilterDrawerProps) {
  const [draft, setDraft] = useState<FilterState>(filters);
  const [preview, setPreview] = useState<CatalogSummaryResponse | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setDraft(filters);
    }
  }, [open, filters]);

  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setLoadingPreview(true);
      setPreviewError(null);
      try {
        const res = await getCatalogSummary(draft, controller.signal);
        setPreview(res);
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setPreviewError(
            err instanceof Error ? err.message : "Gagal memuat ringkasan katalog."
          );
        }
      } finally {
        setLoadingPreview(false);
      }
    }, 140);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, draft]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60"
      role="dialog"
      aria-modal="true"
      aria-labelledby="filter-drawer-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex h-full w-full max-w-md flex-col border-l border-white/[0.08] bg-[#1E1F20] shadow-2xl">
        <header className="flex items-center justify-between border-b border-white/[0.08] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <SlidersHorizontal
              className="h-4 w-4 text-[#A8C7FA]"
              aria-hidden="true"
            />
            <div>
              <h2
                id="filter-drawer-title"
                className="text-base font-semibold text-[#E3E3E3]"
              >
                Filter Budget &amp; Skenario
              </h2>
              <p className="text-xs text-[#9AA0A6]">
                Sesuaikan kriteria rekomendasi katalog
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Tutup panel filter"
            className="flex h-10 w-10 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-6 overflow-y-auto px-5 py-5">
          <div>
            <div className="mb-2 flex items-baseline justify-between gap-2">
              <label
                htmlFor="budget-slider"
                className="text-sm font-medium text-[#E3E3E3]"
              >
                Budget Maksimal
              </label>
              <span className="font-mono text-base font-semibold text-[#A8C7FA]">
                {formatIdr(draft.budget_max)}
              </span>
            </div>

            <input
              id="budget-slider"
              type="range"
              min={3_000_000}
              max={35_000_000}
              step={500_000}
              value={draft.budget_max}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  budget_max: Number(e.target.value),
                }))
              }
              className="range-gemini w-full"
            />

            <div className="mt-1.5 flex justify-between font-mono text-[11px] text-[#9AA0A6]">
              <span>Rp 3 Jt</span>
              <span>Rp 35 Jt</span>
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              {BUDGET_PRESETS.map((preset) => {
                const selected = draft.budget_max === preset.value;
                return (
                  <button
                    key={preset.value}
                    type="button"
                    onClick={() =>
                      setDraft((prev) => ({ ...prev, budget_max: preset.value }))
                    }
                    className={`min-h-[38px] rounded-full border px-3.5 py-1.5 font-mono text-xs font-medium transition ${
                      selected
                        ? "border-[#A8C7FA]/55 bg-[#004A77]/50 text-[#C2E7FF]"
                        : "border-white/[0.1] bg-[#252628] text-[#C4C7C5] hover:border-white/[0.2] hover:text-[#E3E3E3]"
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <p className="mb-2.5 text-sm font-medium text-[#E3E3E3]">
              Skenario Penggunaan
            </p>
            <div className="grid grid-cols-2 gap-2">
              {SCENARIOS.map((scenario) => {
                const selected = draft.scenario === scenario;
                return (
                  <button
                    key={scenario}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setDraft((prev) => ({ ...prev, scenario }))}
                    className={`min-h-[44px] rounded-xl border px-3.5 py-2 text-left text-xs font-medium transition ${
                      selected
                        ? "border-[#A8C7FA]/55 bg-[#004A77]/50 text-[#C2E7FF]"
                        : "border-white/[0.1] bg-[#252628] text-[#C4C7C5] hover:border-white/[0.2] hover:text-[#E3E3E3]"
                    }`}
                  >
                    {scenario}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <p className="mb-2.5 text-sm font-medium text-[#E3E3E3]">
              Kategori Perangkat
            </p>
            <div className="grid grid-cols-3 gap-2">
              {CATEGORIES.map((category) => {
                const selected = draft.category === category;
                return (
                  <button
                    key={category}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setDraft((prev) => ({ ...prev, category }))}
                    className={`min-h-[44px] rounded-xl border px-3 py-2 text-center text-xs font-medium transition ${
                      selected
                        ? "border-[#A8C7FA]/55 bg-[#004A77]/50 text-[#C2E7FF]"
                        : "border-white/[0.1] bg-[#252628] text-[#C4C7C5] hover:border-white/[0.2] hover:text-[#E3E3E3]"
                    }`}
                  >
                    {category}
                  </button>
                );
              })}
            </div>
          </div>

          <div
            className="rounded-2xl border border-white/[0.08] bg-[#252628] p-4"
            aria-live="polite"
          >
            <p className="text-xs font-medium text-[#9AA0A6]">
              Cakupan katalog saat ini
            </p>
            {loadingPreview ? (
              <p className="mt-1.5 text-sm text-[#A8C7FA]">
                Menghitung perangkat yang cocok...
              </p>
            ) : previewError ? (
              <p className="mt-1.5 text-xs text-rose-300">{previewError}</p>
            ) : preview ? (
              <>
                <p className="mt-1 font-mono text-lg font-semibold text-[#E3E3E3]">
                  {preview.matched_count}{" "}
                  <span className="font-sans text-sm font-normal text-[#C4C7C5]">
                    dari {preview.total_count} unit cocok
                  </span>
                </p>
                <p className="mt-1 text-xs text-[#C4C7C5]">
                  Laptop:{" "}
                  <span className="font-mono font-semibold text-[#A8C7FA]">
                    {preview.laptops_matched}
                  </span>{" "}
                  · Smartphone:{" "}
                  <span className="font-mono font-semibold text-[#A8C7FA]">
                    {preview.smartphones_matched}
                  </span>
                </p>
                {preview.matched_count === 0 && (
                  <p className="mt-2 text-xs text-amber-300">
                    Belum ada unit di bawah budget ini. Naikkan batas budget atau ubah kategori ke Semua.
                  </p>
                )}
              </>
            ) : (
              <p className="mt-1 text-xs text-[#9AA0A6]">
                Data ringkasan katalog akan muncul di sini.
              </p>
            )}
          </div>
        </div>

        <footer className="flex items-center gap-2.5 border-t border-white/[0.08] px-5 py-4">
          <button
            type="button"
            onClick={() => setDraft(DEFAULT_FILTERS)}
            className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-full border border-white/[0.12] bg-[#252628] px-4 py-2 text-xs font-medium text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Reset</span>
          </button>

          <button
            type="button"
            onClick={() => {
              onApply(draft);
              onClose();
            }}
            className="min-h-[44px] flex-1 rounded-full bg-[#A8C7FA] px-5 py-2 text-sm font-semibold text-[#062E6F] transition hover:bg-[#C2E7FF]"
          >
            Terapkan Filter
          </button>
        </footer>
      </div>
    </div>
  );
}
