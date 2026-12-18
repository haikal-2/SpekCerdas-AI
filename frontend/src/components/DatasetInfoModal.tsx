import { useEffect } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  RefreshCw,
  TrendingUp,
  Wrench,
  X,
} from "lucide-react";
import { formatIdr } from "../lib/api";
import type { HealthResponse } from "../types";

interface DatasetInfoModalProps {
  open: boolean;
  health: HealthResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  onClose: () => void;
}

const FUNCTION_TOOLS = [
  {
    name: "recommend_gadgets",
    desc: "Skoring & penyaringan katalog CSV sesuai budget, skenario, dan kategori.",
  },
  {
    name: "compare_gadgets",
    desc: "Perbandingan head-to-head spesifikasi dua perangkat dari katalog terkurasi.",
  },
  {
    name: "estimate_used_price",
    desc: "Inferensi regresi RandomForest untuk estimasi rentang harga bekas wajar.",
  },
  {
    name: "search_hardware_glossary",
    desc: "Pencarian semantik FAISS pada glosarium hardware PDF (RAG).",
  },
];

function StatusPill({ ready, label }: { ready: boolean; label: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${
        ready
          ? "border-emerald-400/35 bg-emerald-500/15 text-emerald-300"
          : "border-rose-400/35 bg-rose-500/15 text-rose-300"
      }`}
    >
      {ready ? (
        <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
      ) : (
        <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
      )}
      <span>{label}</span>
    </span>
  );
}

export function DatasetInfoModal({
  open,
  health,
  loading,
  error,
  onRetry,
  onClose,
}: DatasetInfoModalProps) {
  useEffect(() => {
    if (!open) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 sm:p-5"
      role="dialog"
      aria-modal="true"
      aria-labelledby="dataset-modal-title"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[90dvh] w-full max-w-2xl flex-col overflow-hidden rounded-3xl border border-white/[0.1] bg-[#1E1F20] shadow-2xl">
        <header className="flex items-center justify-between border-b border-white/[0.08] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <Database className="h-4 w-4 text-[#A8C7FA]" aria-hidden="true" />
            <div>
              <h2
                id="dataset-modal-title"
                className="text-base font-semibold text-[#E3E3E3]"
              >
                Info Dataset &amp; Arsitektur Model
              </h2>
              <p className="text-xs text-[#9AA0A6]">
                Status langsung dari endpoint kesehatan backend
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Tutup info dataset"
            className="flex h-10 w-10 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          >
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-5">
          {loading && !health ? (
            <div className="rounded-2xl bg-[#252628] p-6 text-center text-sm text-[#C4C7C5]">
              Memuat status dataset, metrik ML, dan indeks RAG...
            </div>
          ) : error && !health ? (
            <div
              role="alert"
              className="rounded-2xl border border-rose-400/35 bg-rose-950/30 p-5 text-sm text-rose-100"
            >
              <p className="font-semibold">Tidak dapat terhubung ke backend</p>
              <p className="mt-1 text-xs text-rose-200">{error}</p>
              <button
                type="button"
                onClick={onRetry}
                className="mt-3 inline-flex min-h-[38px] items-center gap-1.5 rounded-full border border-rose-300/40 bg-rose-500/15 px-4 py-1.5 text-xs font-medium text-rose-100 hover:bg-rose-500/25"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Muat Ulang</span>
              </button>
            </div>
          ) : health ? (
            <>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-2xl bg-[#252628] p-4">
                  <div className="mb-2 flex items-center gap-2 text-xs font-medium text-[#A8C7FA]">
                    <Database className="h-4 w-4" aria-hidden="true" />
                    <span>Katalog Spesifikasi (CSV)</span>
                  </div>
                  <p className="font-mono text-2xl font-semibold text-[#E3E3E3]">
                    {health.dataset.total_devices}{" "}
                    <span className="font-sans text-xs font-normal text-[#C4C7C5]">
                      perangkat terkurasi
                    </span>
                  </p>
                  <p className="mt-1.5 text-xs text-[#C4C7C5]">
                    Laptop:{" "}
                    <span className="font-mono font-semibold text-[#E3E3E3]">
                      {health.dataset.laptops}
                    </span>{" "}
                    · Smartphone:{" "}
                    <span className="font-mono font-semibold text-[#E3E3E3]">
                      {health.dataset.smartphones}
                    </span>
                  </p>
                  <p className="mt-1 font-mono text-xs text-[#9AA0A6]">
                    Rilis {health.dataset.min_release_year}-
                    {health.dataset.max_release_year} ·{" "}
                    {health.dataset.updated_label}
                  </p>
                </div>

                <div className="rounded-2xl bg-[#252628] p-4">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 text-xs font-medium text-emerald-300">
                      <TrendingUp className="h-4 w-4" aria-hidden="true" />
                      <span>Model ML Harga Bekas</span>
                    </span>
                    <StatusPill
                      ready={health.ml_model_ready}
                      label={health.ml_model_ready ? "Aktif" : "Offline"}
                    />
                  </div>
                  <dl className="mt-2 grid grid-cols-3 gap-2 text-xs">
                    <div className="rounded-xl bg-[#1E1F20] p-2">
                      <dt className="text-[11px] text-[#9AA0A6]">R² Score</dt>
                      <dd className="mt-0.5 font-mono font-semibold text-[#A8C7FA]">
                        {health.ml_metrics.r2.toFixed(3)}
                      </dd>
                    </div>
                    <div className="rounded-xl bg-[#1E1F20] p-2">
                      <dt className="text-[11px] text-[#9AA0A6]">MAE</dt>
                      <dd className="mt-0.5 font-mono font-semibold text-[#E3E3E3]">
                        {formatIdr(health.ml_metrics.mae_idr)}
                      </dd>
                    </div>
                    <div className="rounded-xl bg-[#1E1F20] p-2">
                      <dt className="text-[11px] text-[#9AA0A6]">RMSE</dt>
                      <dd className="mt-0.5 font-mono font-semibold text-[#E3E3E3]">
                        {formatIdr(health.ml_metrics.rmse_idr)}
                      </dd>
                    </div>
                  </dl>
                  <p className="mt-2 text-xs text-[#C4C7C5]">
                    Data latih harga bekas:{" "}
                    <span className="font-mono font-semibold text-[#E3E3E3]">
                      {health.used_dataset_rows} baris
                    </span>
                  </p>
                </div>
              </div>

              <div className="rounded-2xl bg-[#252628] p-4">
                <div className="mb-3 flex items-center gap-2 text-xs font-medium text-[#C4C7C5]">
                  <FileText className="h-4 w-4 text-[#A8C7FA]" aria-hidden="true" />
                  <span>Pipeline RAG &amp; Orkestrasi LLM</span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <StatusPill
                    ready={health.faiss_ready}
                    label={health.faiss_ready ? "FAISS Vectorstore Siap" : "FAISS Tidak Aktif"}
                  />
                  <StatusPill
                    ready={health.pdf_ready}
                    label={health.pdf_ready ? "Glosarium PDF Terindeks" : "PDF Belum Dimuat"}
                  />
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#1E1F20] px-3 py-1 font-mono text-xs text-[#C4C7C5]">
                    <Cpu className="h-3.5 w-3.5 text-[#A8C7FA]" aria-hidden="true" />
                    <span>{health.llm_model}</span>
                  </span>
                </div>
              </div>

              <div className="rounded-2xl bg-[#252628] p-4">
                <div className="mb-3 flex items-center gap-2 text-xs font-medium text-[#C4C7C5]">
                  <Wrench className="h-4 w-4 text-[#A8C7FA]" aria-hidden="true" />
                  <span>4 Tool Function Calling Aktif</span>
                </div>
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  {FUNCTION_TOOLS.map((tool) => (
                    <div
                      key={tool.name}
                      className="rounded-xl bg-[#1E1F20] p-3"
                    >
                      <p className="font-mono text-xs font-semibold text-[#A8C7FA]">
                        {tool.name}
                      </p>
                      <p className="mt-1 text-xs leading-relaxed text-[#C4C7C5]">
                        {tool.desc}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
