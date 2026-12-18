import type {
  CatalogSummaryResponse,
  ChatRequest,
  ChatResponse,
  EstimateUsedRequest,
  EstimateUsedResponse,
  FilterState,
  HealthResponse,
} from "../types";

export const DEFAULT_FILTERS: FilterState = {
  budget_max: 10_000_000,
  scenario: "Kuliah/Kantor",
  category: "Semua",
};

export function formatIdr(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "Rp 0";
  }
  const rounded = Math.round(value);
  const abs = Math.abs(rounded);
  const formatted = abs.toLocaleString("id-ID");
  return rounded < 0 ? `-Rp ${formatted}` : `Rp ${formatted}`;
}

export function formatIdrShort(value: number): string {
  if (value >= 1_000_000) {
    const millions = value / 1_000_000;
    const text = Number.isInteger(millions)
      ? millions.toString()
      : millions.toFixed(1).replace(".", ",");
    return `Rp ${text} Jt`;
  }
  return formatIdr(value);
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Permintaan gagal dengan kode ${response.status}.`;
    try {
      const body = (await response.json()) as { detail?: string; message?: string };
      if (typeof body?.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (typeof body?.message === "string" && body.message.trim()) {
        detail = body.message;
      }
    } catch {
      // Non-JSON error body; keep status-based message.
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch("/api/health", { signal });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function getCatalogSummary(
  filters: FilterState,
  signal?: AbortSignal
): Promise<CatalogSummaryResponse> {
  const params = new URLSearchParams({
    budget: String(filters.budget_max),
    scenario: filters.scenario,
    category: filters.category,
  });
  const res = await fetch(`/api/catalog/summary?${params.toString()}`, { signal });
  return parseJsonOrThrow<CatalogSummaryResponse>(res);
}

export async function sendChat(
  payload: ChatRequest,
  signal?: AbortSignal
): Promise<ChatResponse> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  return parseJsonOrThrow<ChatResponse>(res);
}

export async function estimateUsedPrice(
  payload: EstimateUsedRequest,
  signal?: AbortSignal
): Promise<EstimateUsedResponse> {
  const res = await fetch("/api/estimate-used", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  return parseJsonOrThrow<EstimateUsedResponse>(res);
}
