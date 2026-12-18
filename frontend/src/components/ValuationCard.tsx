import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  TrendingDown,
} from "lucide-react";
import { formatIdr } from "../lib/api";
import type { UsedValuation } from "../types";

interface ValuationCardProps {
  valuation: UsedValuation;
}

const STATUS_STYLE: Record<
  UsedValuation["status"],
  {
    icon: typeof CheckCircle2;
    badgeClass: string;
    markerClass: string;
  }
> = {
  "Di Bawah Pasar": {
    icon: TrendingDown,
    badgeClass: "border-emerald-400/40 bg-emerald-500/15 text-emerald-300",
    markerClass: "bg-emerald-300 border-[#131314]",
  },
  "Harga Wajar": {
    icon: CheckCircle2,
    badgeClass: "border-[#A8C7FA]/40 bg-[#A8C7FA]/15 text-[#C2E7FF]",
    markerClass: "bg-[#A8C7FA] border-[#131314]",
  },
  Kemahalan: {
    icon: AlertTriangle,
    badgeClass: "border-rose-400/40 bg-rose-500/15 text-rose-300",
    markerClass: "bg-rose-400 border-[#131314]",
  },
  "Estimasi Pasar": {
    icon: BarChart3,
    badgeClass: "border-white/15 bg-[#282A2C] text-[#E3E3E3]",
    markerClass: "bg-[#E3E3E3] border-[#131314]",
  },
};

export function ValuationCard({ valuation }: ValuationCardProps) {
  const style = STATUS_STYLE[valuation.status] ?? STATUS_STYLE["Estimasi Pasar"];
  const StatusIcon = style.icon;
  const hasOffer = valuation.offered_price_idr > 0;

  const points = [
    valuation.low_price_idr,
    valuation.predicted_price_idr,
    valuation.high_price_idr,
    ...(hasOffer ? [valuation.offered_price_idr] : []),
  ];
  const minPoint = Math.min(...points);
  const maxPoint = Math.max(...points);
  const span = Math.max(
    maxPoint - minPoint,
    valuation.predicted_price_idr * 0.25,
    500_000
  );
  const axisMin = Math.max(0, minPoint - span * 0.18);
  const axisMax = maxPoint + span * 0.18;
  const toPercent = (price: number) =>
    Math.max(2, Math.min(98, ((price - axisMin) / (axisMax - axisMin)) * 100));

  const lowPct = toPercent(valuation.low_price_idr);
  const predPct = toPercent(valuation.predicted_price_idr);
  const highPct = toPercent(valuation.high_price_idr);
  const offerPct = hasOffer ? toPercent(valuation.offered_price_idr) : null;

  const sign = valuation.diff_pct > 0 ? "+" : "";
  const diffPctLabel = `${sign}${valuation.diff_pct.toFixed(1)}%`;

  return (
    <section
      aria-label="Hasil estimasi harga bekas Machine Learning"
      className="rounded-2xl border border-white/[0.08] bg-[#1E1F20] p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-3.5">
        <div className="min-w-0 flex-1">
          <p className="text-xs font-medium text-[#9AA0A6]">
            Hasil Evaluasi Harga Bekas (ML)
          </p>
          <h3 className="mt-0.5 text-base font-semibold leading-snug text-[#E3E3E3]">
            {valuation.brand} {valuation.model_name}{" "}
            <span className="font-normal text-[#C4C7C5]">
              ({valuation.category} · {valuation.release_year})
            </span>
          </h3>
          <p className="mt-1 font-mono text-xs text-[#9AA0A6]">
            {valuation.ram_gb} GB / {valuation.storage_gb} GB · {valuation.condition} · Baterai{" "}
            {valuation.battery_health}%
          </p>
        </div>

        <span
          className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${style.badgeClass}`}
        >
          <StatusIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{valuation.status}</span>
        </span>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-xl bg-[#252628] p-3.5">
          <p className="text-xs font-medium text-[#C4C7C5]">Harga Tawaran</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#E3E3E3]">
            {hasOffer ? formatIdr(valuation.offered_price_idr) : "Tidak dimasukkan"}
          </p>
          {hasOffer ? (
            <p className="mt-1 font-mono text-xs text-[#C4C7C5]">
              Selisih:{" "}
              <span
                className={
                  valuation.status === "Kemahalan"
                    ? "font-semibold text-rose-300"
                    : valuation.status === "Di Bawah Pasar"
                      ? "font-semibold text-emerald-300"
                      : "font-semibold text-[#A8C7FA]"
                }
              >
                {diffPctLabel} ({valuation.diff_idr > 0 ? "+" : ""}
                {formatIdr(valuation.diff_idr)})
              </span>
            </p>
          ) : (
            <p className="mt-1 text-xs text-[#9AA0A6]">
              Estimasi berdasarkan spesifikasi perangkat.
            </p>
          )}
        </div>

        <div className="rounded-xl bg-[#252628] p-3.5">
          <p className="text-xs font-medium text-[#C4C7C5]">Estimasi Wajar ML</p>
          <p className="mt-1 font-mono text-xl font-semibold text-[#A8C7FA]">
            {formatIdr(valuation.predicted_price_idr)}
          </p>
          <p className="mt-1 font-mono text-xs text-[#C4C7C5]">
            Rentang wajar: {formatIdr(valuation.low_price_idr)} -{" "}
            {formatIdr(valuation.high_price_idr)}
          </p>
        </div>
      </div>

      <div className="mt-3.5 rounded-xl bg-[#252628] p-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium text-[#E3E3E3]">
            Posisi Harga terhadap Rentang Pasar Wajar
          </span>
          <span className="font-mono text-[11px] text-[#9AA0A6]">
            Usia {valuation.device_age} thn · Tier CPU {valuation.inferred_cpu_tier}
          </span>
        </div>

        <div className="relative mt-4 mb-2 h-2.5 rounded-full bg-[#333537]">
          <div
            className="absolute top-0 h-full rounded-full bg-[#A8C7FA]/65"
            style={{
              left: `${lowPct}%`,
              width: `${Math.max(4, highPct - lowPct)}%`,
            }}
            title={`Rentang wajar: ${formatIdr(valuation.low_price_idr)} - ${formatIdr(valuation.high_price_idr)}`}
          />

          <div
            className="absolute top-1/2 h-4 w-0.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#E3E3E3]"
            style={{ left: `${predPct}%` }}
            title={`Estimasi ML: ${formatIdr(valuation.predicted_price_idr)}`}
          />

          {offerPct !== null && (
            <div
              className={`absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 ${style.markerClass}`}
              style={{ left: `${offerPct}%` }}
              title={`Harga Tawaran: ${formatIdr(valuation.offered_price_idr)}`}
            />
          )}
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#9AA0A6]">
          <span>Batas Bawah: {formatIdr(valuation.low_price_idr)}</span>
          <span className="text-[#A8C7FA]">
            Tengah ML: {formatIdr(valuation.predicted_price_idr)}
          </span>
          <span>Batas Atas: {formatIdr(valuation.high_price_idr)}</span>
        </div>
      </div>

      {valuation.status_detail && (
        <p className="mt-3 text-sm leading-relaxed text-[#D3D6D4]">
          {valuation.status_detail}
        </p>
      )}

      {valuation.tips && valuation.tips.length > 0 && (
        <div className="mt-3.5 border-t border-white/[0.08] pt-3">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-medium text-[#E3E3E3]">
            <ClipboardCheck className="h-3.5 w-3.5 text-[#A8C7FA]" aria-hidden="true" />
            <span>Tips inspeksi sebelum transaksi</span>
          </div>
          <ul className="space-y-1.5 text-xs leading-relaxed text-[#C4C7C5]">
            {valuation.tips.map((tip, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#9AA0A6]" />
                <span>{tip}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
