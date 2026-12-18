import { useEffect, useRef } from "react";
import { ArrowUp, Calculator, SlidersHorizontal } from "lucide-react";
import type { CatalogSummaryResponse, FilterState } from "../types";

interface ChatComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  isLoading: boolean;
  filters: FilterState;
  hasCustomFilter: boolean;
  summary: CatalogSummaryResponse | null;
  summaryLoading: boolean;
  onOpenFilter: () => void;
  onOpenEstimator: () => void;
  inputRef?: React.RefObject<HTMLTextAreaElement>;
}

function formatCompactBudget(amount: number): string {
  const millions = amount / 1_000_000;
  if (Number.isInteger(millions)) {
    return `Rp ${millions} Jt`;
  }
  return `Rp ${millions.toFixed(1).replace(".", ",")} Jt`;
}

export function ChatComposer({
  value,
  onChange,
  onSubmit,
  isLoading,
  filters,
  hasCustomFilter,
  summary,
  summaryLoading,
  onOpenFilter,
  onOpenEstimator,
  inputRef,
}: ChatComposerProps) {
  const internalRef = useRef<HTMLTextAreaElement>(null);
  const textareaRef = inputRef ?? internalRef;

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`;
  }, [value, textareaRef]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (value.trim() && !isLoading) {
        onSubmit();
      }
    }
  };

  const canSend = value.trim().length > 0 && !isLoading;
  const matchedLabel = summaryLoading
    ? "..."
    : summary
      ? `${summary.matched_count} unit`
      : null;

  return (
    <div className="mx-auto w-full max-w-[760px]">
      {/* Compact floating feature buttons above the chat composer */}
      <div className="mb-2.5 flex flex-wrap items-center justify-center gap-2 sm:justify-start">
        <button
          type="button"
          onClick={onOpenFilter}
          className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-xs font-medium shadow-sm transition duration-200 hover:-translate-y-[1px] ${
            hasCustomFilter
              ? "border-[#5EEAD4]/40 bg-[#1B262B] text-[#CCFBF1] hover:border-[#5EEAD4]/60"
              : "border-white/[0.1] bg-[#1E1F20] text-[#C4C7C5] hover:border-white/[0.2] hover:bg-[#282A2C] hover:text-[#E3E3E3]"
          }`}
          aria-label="Ubah Filter Budget dan Skenario"
        >
          <SlidersHorizontal
            className={`h-3.5 w-3.5 shrink-0 ${
              hasCustomFilter ? "text-[#5EEAD4]" : "text-[#9AA0A6]"
            }`}
            aria-hidden="true"
          />
          <span>{filters.scenario}</span>
          <span className="text-[#9AA0A6]" aria-hidden="true">
            ·
          </span>
          <span className="font-mono text-[11.5px]">
            {formatCompactBudget(filters.budget_max)}
          </span>
          {filters.category !== "Semua" && (
            <>
              <span className="text-[#9AA0A6]" aria-hidden="true">
                ·
              </span>
              <span>{filters.category}</span>
            </>
          )}
          {matchedLabel && (
            <>
              <span className="text-[#9AA0A6]" aria-hidden="true">
                ·
              </span>
              <span className="font-mono text-[11.5px] text-[#5EEAD4]">
                {matchedLabel}
              </span>
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onOpenEstimator}
          className="inline-flex min-h-[36px] items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#1E1F20] px-3.5 py-1.5 text-xs font-medium text-[#C4C7C5] shadow-sm transition duration-200 hover:-translate-y-[1px] hover:border-white/[0.2] hover:bg-[#282A2C] hover:text-[#E3E3E3]"
          aria-label="Buka Kalkulator Harga Bekas ML"
        >
          <Calculator className="h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
          <span>Cek Harga Bekas</span>
        </button>
      </div>

      {/* Gemini-style rounded composer with soft logo-palette illumination on focus */}
      <div className={`composer-shell ${canSend ? "is-active" : ""}`}>
        <div className="composer-inner px-4 py-3 sm:px-5">
          <div className="flex items-end gap-3">
            <label htmlFor="spekcerdas-prompt" className="sr-only">
              Masukkan pertanyaan gadget Anda
            </label>
            <textarea
              id="spekcerdas-prompt"
              ref={textareaRef}
              rows={1}
              value={value}
              onChange={(e) => onChange(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              placeholder="Tanyakan SpekCerdas tentang laptop, HP, perbandingan, atau istilah hardware"
              className="prompt-textarea max-h-[168px] min-h-[36px] w-full resize-none bg-transparent py-1.5 text-[15px] leading-relaxed text-[#E3E3E3] placeholder:text-[#9AA0A6] disabled:opacity-60"
            />

            <button
              type="button"
              onClick={onSubmit}
              disabled={!canSend}
              aria-label="Kirim pesan"
              className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-full transition duration-200 ${
                canSend
                  ? "bg-gradient-to-tr from-[#2DD4BF] via-[#60A5FA] to-[#A78BFA] text-[#09101A] shadow-[0_2px_12px_rgba(96,165,250,0.35)] hover:brightness-110"
                  : "cursor-not-allowed bg-[#2B2D30] text-[#75797E]"
              }`}
            >
              <ArrowUp className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
