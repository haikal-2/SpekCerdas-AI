export type CategoryFilter = "Semua" | "Laptop" | "Smartphone";
export type DeviceCategory = "Laptop" | "Smartphone";
export type ScenarioOption =
  | "Kuliah/Kantor"
  | "Desain/Editing"
  | "Konten Kreator"
  | "Gaming";
export type ConditionOption = "Mulus" | "Baik" | "Lecet Pemakaian";

export interface FilterState {
  budget_max: number;
  scenario: ScenarioOption;
  category: CategoryFilter;
}

export interface HealthResponse {
  status: string;
  dataset: {
    total_devices: number;
    laptops: number;
    smartphones: number;
    min_release_year: number;
    max_release_year: number;
    updated_label: string;
  };
  used_dataset_rows: number;
  ml_model_ready: boolean;
  ml_metrics: {
    r2: number;
    mae_idr: number;
    rmse_idr: number;
  };
  faiss_ready: boolean;
  pdf_ready: boolean;
  llm_model: string;
}

export interface CatalogSummaryResponse {
  matched_count: number;
  total_count: number;
  laptops_matched: number;
  smartphones_matched: number;
  min_release_year: number;
  max_release_year: number;
  budget: number;
  scenario: string;
  category: string;
  brands: string[];
}

export interface DeviceRecommendation {
  device_id: string;
  name: string;
  brand: string;
  category: string;
  release_year: number;
  price_idr: number;
  price_display: string;
  match_score: number;
  cpu: string;
  gpu: string;
  ram_gb: number;
  ram_storage_display: string;
  screen_display: string;
  weight_display: string;
  weight_screen_display: string;
  battery_display: string;
  tdp_display: string;
  why_it_fits?: string;
  tradeoff?: string;
}

export interface UsedValuation {
  category: DeviceCategory;
  brand: string;
  model_name: string;
  release_year: number;
  ram_gb: number;
  storage_gb: number;
  condition: ConditionOption;
  battery_health: number;
  inferred_cpu_tier: string | number;
  device_age: number;
  low_price_idr: number;
  predicted_price_idr: number;
  high_price_idr: number;
  offered_price_idr: number;
  diff_idr: number;
  diff_pct: number;
  status: "Di Bawah Pasar" | "Harga Wajar" | "Kemahalan" | "Estimasi Pasar";
  status_detail: string;
  tips: string[];
}

export interface ChatHistoryItem {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  message: string;
  history: ChatHistoryItem[];
  filters: FilterState;
}

export interface ChatResponse {
  reply: string;
  tools_used: string[];
  sources_used: string[];
  matched_devices: DeviceRecommendation[];
  comparison: {
    device_a: Record<string, unknown>;
    device_b: Record<string, unknown>;
  } | null;
  valuation: UsedValuation | null;
  follow_ups: string[];
  intent: string;
}

export interface EstimateUsedRequest {
  category: DeviceCategory;
  brand: string;
  model_name: string;
  release_year: number;
  ram_gb: number;
  storage_gb: number;
  condition: ConditionOption;
  battery_health: number;
  offered_price_idr: number;
}

export interface EstimateUsedResponse {
  valuation: UsedValuation;
  analysis: string;
  tools_used: string[];
  sources_used: string[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: number;
  tools_used?: string[];
  sources_used?: string[];
  matched_devices?: DeviceRecommendation[];
  valuation?: UsedValuation | null;
  follow_ups?: string[];
  error?: string;
  retryPayload?: { type: "chat"; text: string } | { type: "estimate"; payload: EstimateUsedRequest };
}

export interface ChatSession {
  id: string;
  title: string;
  updatedAt: number;
  messages: ChatMessage[];
}
