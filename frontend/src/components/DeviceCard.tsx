import {
  Battery,
  Cpu,
  Gauge,
  HardDrive,
  Monitor,
  Scale,
} from "lucide-react";
import type { DeviceRecommendation } from "../types";

interface DeviceCardProps {
  device: DeviceRecommendation;
}

export function DeviceCard({ device }: DeviceCardProps) {
  const clampedScore = Math.max(0, Math.min(100, Math.round(device.match_score || 0)));

  return (
    <article className="flex flex-col justify-between rounded-2xl border border-white/[0.08] bg-[#1E1F20] p-4 transition hover:border-white/[0.16]">
      <div>
        <div className="mb-2.5 flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0 flex-1">
            <div className="mb-1 flex flex-wrap items-center gap-1.5 text-[11px] font-medium text-[#C4C7C5]">
              <span className="rounded-md bg-[#282A2C] px-2 py-0.5">
                {device.category}
              </span>
              <span className="rounded-md bg-[#282A2C] px-2 py-0.5 font-mono">
                {device.release_year}
              </span>
            </div>
            <h3 className="text-sm font-semibold leading-snug text-[#E3E3E3]">
              {device.name}
            </h3>
          </div>

          <p className="shrink-0 font-mono text-sm font-semibold text-[#A8C7FA]">
            {device.price_display}
          </p>
        </div>

        <div className="mb-3">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="text-[#9AA0A6]">Skor kecocokan</span>
            <span className="font-mono font-medium text-[#E3E3E3]">
              {clampedScore}/100
            </span>
          </div>
          <div
            className="h-1.5 w-full overflow-hidden rounded-full bg-[#2E3032]"
            role="progressbar"
            aria-valuenow={clampedScore}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label={`Skor kecocokan ${device.name}: ${clampedScore} dari 100`}
          >
            <div
              className="h-full rounded-full bg-[#A8C7FA]"
              style={{ width: `${clampedScore}%` }}
            />
          </div>
        </div>

        <dl className="grid grid-cols-1 gap-1.5 text-xs text-[#E3E3E3] sm:grid-cols-2">
          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <Cpu className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">CPU / GPU</dt>
              <dd className="leading-snug text-[#E3E3E3]">
                {device.cpu}
                {device.gpu ? ` · ${device.gpu}` : ""}
              </dd>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <HardDrive className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">RAM &amp; Storage</dt>
              <dd className="font-mono leading-snug text-[#E3E3E3]">
                {device.ram_storage_display}
              </dd>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <Monitor className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">Layar</dt>
              <dd className="leading-snug text-[#E3E3E3]">
                {device.screen_display}
              </dd>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <Scale className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">Bobot</dt>
              <dd className="font-mono leading-snug text-[#E3E3E3]">
                {device.weight_display}
              </dd>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <Battery className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">Baterai</dt>
              <dd className="font-mono leading-snug text-[#E3E3E3]">
                {device.battery_display}
              </dd>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded-xl bg-[#252628] px-2.5 py-2">
            <Gauge className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9AA0A6]" aria-hidden="true" />
            <div className="min-w-0">
              <dt className="text-[11px] text-[#9AA0A6]">TDP / Daya</dt>
              <dd className="font-mono leading-snug text-[#E3E3E3]">
                {device.tdp_display}
              </dd>
            </div>
          </div>
        </dl>
      </div>

      {(device.why_it_fits || device.tradeoff) && (
        <div className="mt-3 space-y-1 border-t border-white/[0.07] pt-2.5 text-xs leading-relaxed">
          {device.why_it_fits && (
            <p className="text-[#D3D6D4]">
              <span className="font-medium text-[#A8C7FA]">Cocok karena:</span>{" "}
              {device.why_it_fits}
            </p>
          )}
          {device.tradeoff && (
            <p className="text-[#C4C7C5]">
              <span className="font-medium text-[#E3E3E3]">Catatan:</span>{" "}
              {device.tradeoff}
            </p>
          )}
        </div>
      )}
    </article>
  );
}
