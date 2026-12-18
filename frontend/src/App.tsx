import { useCallback, useEffect, useRef, useState } from "react";
import { Menu, SquarePen } from "lucide-react";
import { SpeedInsights } from "@vercel/speed-insights/react";
import { ChatComposer } from "./components/ChatComposer";
import { ChatThread } from "./components/ChatThread";
import { DatasetInfoModal } from "./components/DatasetInfoModal";
import { EstimatorModal } from "./components/EstimatorModal";
import { FilterDrawer } from "./components/FilterDrawer";
import { HeroView } from "./components/HeroView";
import { Sidebar } from "./components/Sidebar";
import { SplashScreen } from "./components/SplashScreen";
import {
  DEFAULT_FILTERS,
  estimateUsedPrice,
  formatIdr,
  getCatalogSummary,
  getHealth,
  sendChat,
} from "./lib/api";
import type {
  CatalogSummaryResponse,
  ChatHistoryItem,
  ChatMessage,
  ChatSession,
  EstimateUsedRequest,
  FilterState,
  HealthResponse,
} from "./types";

const STORAGE_KEY = "spekcerdas_chat_sessions_v1";

type OpenModal = "none" | "filter" | "estimator" | "dataset";

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function makeSessionTitle(text: string): string {
  const cleaned = text.replace(/\s+/g, " ").trim();
  if (cleaned.length <= 44) return cleaned;
  return `${cleaned.slice(0, 44).trim()}...`;
}

function loadSavedSessions(): ChatSession[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 20) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [filters, setFilters] = useState<FilterState>(DEFAULT_FILTERS);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [summary, setSummary] = useState<CatalogSummaryResponse | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(true);

  const [sessions, setSessions] = useState<ChatSession[]>(() => loadSavedSessions());
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [inputValue, setInputValue] = useState("");
  const [isSending, setIsSending] = useState(false);

  const [sidebarExpanded, setSidebarExpanded] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [openModal, setOpenModal] = useState<OpenModal>("none");
  const [showSplash, setShowSplash] = useState(true);

  const handleSplashFinish = useCallback(() => {
    setShowSplash(false);
  }, []);

  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 20)));
    } catch {
      // Ignore storage quota errors in restricted browsing modes.
    }
  }, [sessions]);

  const syncSessionMessages = useCallback(
    (sessionId: string, titleSeed: string, nextMessages: ChatMessage[]) => {
      setSessions((prev) => {
        const existing = prev.find((s) => s.id === sessionId);
        const updated: ChatSession = {
          id: sessionId,
          title: existing?.title ?? makeSessionTitle(titleSeed),
          updatedAt: Date.now(),
          messages: nextMessages,
        };
        return [updated, ...prev.filter((s) => s.id !== sessionId)].slice(0, 20);
      });
    },
    []
  );

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await getHealth();
      setHealth(data);
    } catch (err) {
      setHealthError(
        err instanceof Error ? err.message : "Gagal memeriksa kesehatan layanan."
      );
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    const controller = new AbortController();
    setSummaryLoading(true);
    getCatalogSummary(filters, controller.signal)
      .then((res) => setSummary(res))
      .catch((err) => {
        if ((err as Error).name !== "AbortError") {
          setSummary(null);
        }
      })
      .finally(() => setSummaryLoading(false));

    return () => controller.abort();
  }, [filters]);

  const hasCustomFilter =
    filters.budget_max !== DEFAULT_FILTERS.budget_max ||
    filters.scenario !== DEFAULT_FILTERS.scenario ||
    filters.category !== DEFAULT_FILTERS.category;

  const isChatActive = messages.length > 0;

  const buildHistory = useCallback((sourceMessages: ChatMessage[]): ChatHistoryItem[] => {
    return sourceMessages
      .filter((m) => !m.error && m.content.trim().length > 0)
      .slice(-10)
      .map((m) => ({ role: m.role, content: m.content }));
  }, []);

  const executeChatRequest = useCallback(
    async (
      sessionId: string,
      titleSeed: string,
      text: string,
      priorMessages: ChatMessage[],
      withUserMessages: ChatMessage[]
    ) => {
      setIsSending(true);
      try {
        const res = await sendChat({
          message: text,
          history: buildHistory(priorMessages),
          filters,
        });

        const assistantMsg: ChatMessage = {
          id: makeId(),
          role: "assistant",
          content: res.reply,
          timestamp: Date.now(),
          tools_used: res.tools_used,
          sources_used: res.sources_used,
          matched_devices: res.matched_devices,
          valuation: res.valuation,
          follow_ups: res.follow_ups,
        };
        const updated = [...withUserMessages, assistantMsg];
        setMessages(updated);
        syncSessionMessages(sessionId, titleSeed, updated);
      } catch (err) {
        const errorMsg: ChatMessage = {
          id: makeId(),
          role: "assistant",
          content: "",
          timestamp: Date.now(),
          error:
            err instanceof Error
              ? err.message
              : "Terjadi kesalahan saat menghubungi server SpekCerdas AI.",
          retryPayload: { type: "chat", text },
        };
        const updated = [...withUserMessages, errorMsg];
        setMessages(updated);
        syncSessionMessages(sessionId, titleSeed, updated);
      } finally {
        setIsSending(false);
      }
    },
    [buildHistory, filters, syncSessionMessages]
  );

  const handleSubmitPrompt = useCallback(
    (overridePrompt?: string) => {
      const text = (overridePrompt ?? inputValue).trim();
      if (!text || isSending) return;

      const sessionId = activeSessionId ?? makeId();
      if (!activeSessionId) {
        setActiveSessionId(sessionId);
      }

      const userMsg: ChatMessage = {
        id: makeId(),
        role: "user",
        content: text,
        timestamp: Date.now(),
      };

      const priorSnapshot = [...messages];
      const nextMessages = [...priorSnapshot, userMsg];
      setMessages(nextMessages);
      syncSessionMessages(sessionId, text, nextMessages);
      if (!overridePrompt) {
        setInputValue("");
      }
      setOpenModal("none");
      void executeChatRequest(sessionId, text, text, priorSnapshot, nextMessages);
    },
    [
      activeSessionId,
      inputValue,
      isSending,
      messages,
      syncSessionMessages,
      executeChatRequest,
    ]
  );

  const executeEstimateRequest = useCallback(
    async (
      sessionId: string,
      titleSeed: string,
      payload: EstimateUsedRequest,
      withUserMessages: ChatMessage[]
    ) => {
      setIsSending(true);
      try {
        const res = await estimateUsedPrice(payload);
        const mergedSources =
          res.sources_used && res.sources_used.length > 0
            ? res.sources_used
            : ["Regresi ML", "Function Calling"];
        const mergedTools =
          res.tools_used && res.tools_used.length > 0
            ? res.tools_used
            : ["estimate_used_price"];

        const assistantMsg: ChatMessage = {
          id: makeId(),
          role: "assistant",
          content: res.analysis,
          timestamp: Date.now(),
          valuation: res.valuation,
          sources_used: mergedSources,
          tools_used: mergedTools,
          follow_ups: [
            `Apakah ${payload.brand} ${payload.model_name} masih layak dibeli tahun ini?`,
            `Rekomendasikan alternatif ${payload.category.toLowerCase()} baru di kisaran ${formatIdr(payload.offered_price_idr)}`,
          ],
        };
        const updated = [...withUserMessages, assistantMsg];
        setMessages(updated);
        syncSessionMessages(sessionId, titleSeed, updated);
      } catch (err) {
        const errorMsg: ChatMessage = {
          id: makeId(),
          role: "assistant",
          content: "",
          timestamp: Date.now(),
          error:
            err instanceof Error
              ? err.message
              : "Gagal menghitung estimasi harga bekas dari model ML.",
          retryPayload: { type: "estimate", payload },
        };
        const updated = [...withUserMessages, errorMsg];
        setMessages(updated);
        syncSessionMessages(sessionId, titleSeed, updated);
      } finally {
        setIsSending(false);
      }
    },
    [syncSessionMessages]
  );

  const handleSubmitEstimate = useCallback(
    (payload: EstimateUsedRequest) => {
      if (isSending) return;
      setOpenModal("none");

      const sessionId = activeSessionId ?? makeId();
      if (!activeSessionId) {
        setActiveSessionId(sessionId);
      }

      const titleSeed = `Cek harga bekas ${payload.brand} ${payload.model_name}`;
      const summaryText = `Cek harga bekas: ${payload.brand} ${payload.model_name} (${payload.category} · ${payload.release_year}), ${payload.ram_gb} GB / ${payload.storage_gb} GB, kondisi ${payload.condition}, baterai ${payload.battery_health}%, tawaran ${formatIdr(payload.offered_price_idr)}.`;

      const userMsg: ChatMessage = {
        id: makeId(),
        role: "user",
        content: summaryText,
        timestamp: Date.now(),
      };
      const nextMessages = [...messages, userMsg];
      setMessages(nextMessages);
      syncSessionMessages(sessionId, titleSeed, nextMessages);
      void executeEstimateRequest(sessionId, titleSeed, payload, nextMessages);
    },
    [
      activeSessionId,
      isSending,
      messages,
      syncSessionMessages,
      executeEstimateRequest,
    ]
  );

  const handleRetry = useCallback(
    (failedMsg: ChatMessage) => {
      if (!failedMsg.retryPayload || isSending) return;
      const sessionId = activeSessionId ?? makeId();
      const withoutFailed = messages.filter((m) => m.id !== failedMsg.id);
      setMessages(withoutFailed);

      if (failedMsg.retryPayload.type === "chat") {
        const historyBase = withoutFailed.slice(0, -1);
        void executeChatRequest(
          sessionId,
          failedMsg.retryPayload.text,
          failedMsg.retryPayload.text,
          historyBase,
          withoutFailed
        );
      } else {
        const p = failedMsg.retryPayload.payload;
        void executeEstimateRequest(
          sessionId,
          `Cek harga bekas ${p.brand} ${p.model_name}`,
          p,
          withoutFailed
        );
      }
    },
    [activeSessionId, isSending, messages, executeChatRequest, executeEstimateRequest]
  );

  const handleNewChat = useCallback(() => {
    setActiveSessionId(null);
    setMessages([]);
    setInputValue("");
    setOpenModal("none");
    window.setTimeout(() => inputRef.current?.focus(), 50);
  }, []);

  const handleSelectSession = useCallback(
    (id: string) => {
      const target = sessions.find((s) => s.id === id);
      if (!target) return;
      setActiveSessionId(target.id);
      setMessages(target.messages);
      setOpenModal("none");
    },
    [sessions]
  );

  const handleDeleteSession = useCallback(
    (id: string) => {
      setSessions((prev) => prev.filter((s) => s.id !== id));
      if (activeSessionId === id) {
        setActiveSessionId(null);
        setMessages([]);
      }
    },
    [activeSessionId]
  );

  const shortModelName = health?.llm_model
    ? health.llm_model.replace(/^models\//, "")
    : null;

  return (
    <div className="flex min-h-[100dvh] w-full bg-[#131314] text-[#E3E3E3]">
      <SplashScreen visible={showSplash} onFinish={handleSplashFinish} />

      <Sidebar
        expanded={sidebarExpanded}
        mobileOpen={mobileMenuOpen}
        sessions={sessions}
        activeSessionId={activeSessionId}
        totalDevices={health?.dataset.total_devices}
        onToggleExpand={() => setSidebarExpanded((prev) => !prev)}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onDeleteSession={handleDeleteSession}
        onOpenDatasetInfo={() => setOpenModal("dataset")}
      />

      <div className="flex min-h-[100dvh] min-w-0 flex-1 flex-col">
        {/* Gemini-style minimal top header */}
        <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between bg-[#131314]/90 px-3 backdrop-blur-sm sm:px-5">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Buka menu navigasi"
              className="flex h-11 w-11 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#282A2C] hover:text-[#E3E3E3] md:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={handleNewChat}
              className="flex items-center gap-2 rounded-full px-1.5 py-1 transition hover:bg-[#1E1F20]"
              title="SpekCerdas AI · Kembali ke awal"
            >
              <img
                src="/logo.png"
                alt="SpekCerdas AI"
                className="h-6 w-6 shrink-0 object-contain"
              />
              <span className="text-lg font-medium tracking-tight text-[#E3E3E3]">
                SpekCerdas
              </span>
              {shortModelName && (
                <span className="hidden text-xs text-[#9AA0A6] sm:inline">
                  {shortModelName}
                </span>
              )}
            </button>
          </div>

          <button
            type="button"
            onClick={handleNewChat}
            aria-label="Chat baru"
            title="Chat baru"
            className="flex h-11 w-11 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#282A2C] hover:text-[#E3E3E3] md:hidden"
          >
            <SquarePen className="h-[18px] w-[18px]" aria-hidden="true" />
          </button>
        </header>

        <main className="flex min-h-0 flex-1 flex-col">
          {!isChatActive ? (
            <HeroView
              inputValue={inputValue}
              onInputChange={setInputValue}
              onSubmitPrompt={handleSubmitPrompt}
              isLoading={isSending}
              filters={filters}
              hasCustomFilter={hasCustomFilter}
              summary={summary}
              summaryLoading={summaryLoading}
              health={health}
              onOpenFilter={() => setOpenModal("filter")}
              onOpenEstimator={() => setOpenModal("estimator")}
              inputRef={inputRef}
            />
          ) : (
            <div className="flex h-[calc(100dvh-56px)] flex-col">
              <div className="flex-1 overflow-y-auto">
                <ChatThread
                  messages={messages}
                  isLoading={isSending}
                  onFollowUpClick={(text) => handleSubmitPrompt(text)}
                  onRetry={handleRetry}
                />
              </div>

              <div className="shrink-0 bg-[#131314] px-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-2 sm:px-6">
                <ChatComposer
                  value={inputValue}
                  onChange={setInputValue}
                  onSubmit={() => handleSubmitPrompt()}
                  isLoading={isSending}
                  filters={filters}
                  hasCustomFilter={hasCustomFilter}
                  summary={summary}
                  summaryLoading={summaryLoading}
                  onOpenFilter={() => setOpenModal("filter")}
                  onOpenEstimator={() => setOpenModal("estimator")}
                  inputRef={inputRef}
                />
                <p className="mt-2.5 text-center text-[11px] text-[#9AA0A6]">
                  SpekCerdas AI merujuk katalog kurasi, model ML, dan glosarium PDF. Periksa ulang spesifikasi sebelum membeli.
                </p>
              </div>
            </div>
          )}
        </main>
      </div>

      <FilterDrawer
        open={openModal === "filter"}
        filters={filters}
        onClose={() => setOpenModal("none")}
        onApply={(next) => setFilters(next)}
      />

      <EstimatorModal
        open={openModal === "estimator"}
        isSubmitting={isSending}
        onClose={() => setOpenModal("none")}
        onSubmit={handleSubmitEstimate}
      />

      <DatasetInfoModal
        open={openModal === "dataset"}
        health={health}
        loading={healthLoading}
        error={healthError}
        onRetry={() => void loadHealth()}
        onClose={() => setOpenModal("none")}
      />
      <SpeedInsights />
    </div>
  );
}
