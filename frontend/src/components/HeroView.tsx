import { motion, useReducedMotion } from "framer-motion";
import { BookOpen, Laptop, Scale } from "lucide-react";
import { ChatComposer } from "./ChatComposer";
import type {
  CatalogSummaryResponse,
  FilterState,
  HealthResponse,
} from "../types";

interface HeroViewProps {
  inputValue: string;
  onInputChange: (val: string) => void;
  onSubmitPrompt: (overridePrompt?: string) => void;
  isLoading: boolean;
  filters: FilterState;
  hasCustomFilter: boolean;
  summary: CatalogSummaryResponse | null;
  summaryLoading: boolean;
  health: HealthResponse | null;
  onOpenFilter: () => void;
  onOpenEstimator: () => void;
  inputRef: React.RefObject<HTMLTextAreaElement>;
}

const SUGGESTION_PROMPTS = [
  {
    icon: Laptop,
    label: "Laptop tipis kuliah di bawah Rp 10 juta",
    prompt: "Rekomendasikan laptop tipis untuk kuliah terbaik di bawah Rp 10 juta",
  },
  {
    icon: Scale,
    label: "Bandingkan Vivobook 14 OLED vs MacBook Air M2",
    prompt: "Bandingkan ASUS Vivobook 14 OLED M1405YA vs MacBook Air 13 M2",
  },
  {
    icon: BookOpen,
    label: "Arti TDP prosesor dan beda IPS vs OLED",
    prompt: "Jelaskan arti TDP prosesor dan perbedaan layar IPS vs OLED",
  },
];

export function HeroView({
  inputValue,
  onInputChange,
  onSubmitPrompt,
  isLoading,
  filters,
  hasCustomFilter,
  summary,
  summaryLoading,
  health,
  onOpenFilter,
  onOpenEstimator,
  inputRef,
}: HeroViewProps) {
  const shouldReduceMotion = useReducedMotion();
  const totalDevices = health?.dataset.total_devices ?? summary?.total_count ?? 62;
  const minYear = health?.dataset.min_release_year ?? summary?.min_release_year ?? 2022;
  const maxYear = health?.dataset.max_release_year ?? summary?.max_release_year ?? 2025;

  const enter = (delay: number) =>
    shouldReduceMotion
      ? {}
      : {
          initial: { opacity: 0, y: 12 },
          animate: { opacity: 1, y: 0 },
          transition: { duration: 0.4, delay, ease: [0.16, 1, 0.3, 1] as const },
        };

  return (
    <div className="mx-auto flex min-h-[calc(100dvh-56px)] w-full max-w-[820px] flex-col justify-between px-4 pb-5 pt-6 sm:px-6">
      <div className="my-auto flex w-full flex-col items-center py-4">
        <motion.div
          {...enter(0.04)}
          className="mb-8 w-full max-w-[760px] text-left"
        >
          <div className="flex items-center gap-2.5">
            <img
              src="/logo.png"
              alt=""
              aria-hidden="true"
              className="h-7 w-7 shrink-0 object-contain drop-shadow-[0_0_10px_rgba(45,212,191,0.28)]"
            />
            <p className="brand-greeting-text text-base font-semibold sm:text-lg">
              Halo, Sobat Tekno
            </p>
          </div>
          <h1 className="mt-1.5 text-[clamp(1.75rem,3.2vw,2.45rem)] font-medium leading-[1.2] tracking-tight text-[#E3E3E3]">
            Ada kebutuhan gadget apa hari ini?
          </h1>
        </motion.div>

        <motion.div {...enter(0.12)} className="w-full">
          <ChatComposer
            value={inputValue}
            onChange={onInputChange}
            onSubmit={() => onSubmitPrompt()}
            isLoading={isLoading}
            filters={filters}
            hasCustomFilter={hasCustomFilter}
            summary={summary}
            summaryLoading={summaryLoading}
            onOpenFilter={onOpenFilter}
            onOpenEstimator={onOpenEstimator}
            inputRef={inputRef}
          />
        </motion.div>

        <motion.div
          {...enter(0.2)}
          className="mt-4 flex w-full max-w-[760px] flex-wrap items-center gap-2"
          aria-label="Saran pertanyaan cepat"
        >
          {SUGGESTION_PROMPTS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.label}
                type="button"
                disabled={isLoading}
                onClick={() => onSubmitPrompt(item.prompt)}
                className="inline-flex min-h-[40px] items-center gap-2 rounded-full border border-white/[0.08] bg-[#1E1F20]/90 px-4 py-2 text-left text-[13px] font-normal text-[#C4C7C5] transition duration-200 hover:-translate-y-[1px] hover:border-white/[0.18] hover:bg-[#282A2C] hover:text-[#E3E3E3] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Icon className="h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </motion.div>
      </div>

      <p className="pt-4 text-center text-xs text-[#9AA0A6]">
        Katalog terkurasi {totalDevices} perangkat ({minYear}-{maxYear}). Estimasi harga bekas ML dan glosarium PDF bersifat referensial.
      </p>
    </div>
  );
}
