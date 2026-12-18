import { useEffect, useRef } from "react";
import { motion, useReducedMotion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertCircle, RotateCcw } from "lucide-react";
import { DeviceCard } from "./DeviceCard";
import { SourceBadges } from "./SourceBadges";
import { ValuationCard } from "./ValuationCard";
import type { ChatMessage } from "../types";

interface ChatThreadProps {
  messages: ChatMessage[];
  isLoading: boolean;
  onFollowUpClick: (text: string) => void;
  onRetry: (message: ChatMessage) => void;
}

function AssistantMark({ thinking = false }: { thinking?: boolean }) {
  return (
    <span
      className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center"
      aria-hidden="true"
    >
      <img
        src="/logo.png"
        alt=""
        className={`h-6 w-6 object-contain ${thinking ? "logo-think" : ""}`}
      />
    </span>
  );
}

export function ChatThread({
  messages,
  isLoading,
  onFollowUpClick,
  onRetry,
}: ChatThreadProps) {
  const shouldReduceMotion = useReducedMotion();
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isLoading]);

  const lastAssistantId = [...messages]
    .reverse()
    .find((m) => m.role === "assistant")?.id;

  return (
    <div
      className="mx-auto flex w-full max-w-[760px] flex-col gap-7 px-4 pb-8 pt-6 sm:px-6"
      role="log"
      aria-live="polite"
      aria-label="Riwayat percakapan"
    >
      {messages.map((msg) => {
        if (msg.role === "user") {
          return (
            <motion.div
              key={msg.id}
              initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }}
              className="flex justify-end"
            >
              <div className="max-w-[85%] rounded-3xl rounded-tr-md bg-[#282A2C] px-4 py-3 text-[15px] leading-relaxed text-[#E3E3E3] sm:max-w-[75%]">
                <p className="whitespace-pre-wrap break-words">{msg.content}</p>
              </div>
            </motion.div>
          );
        }

        const isLatestAssistant = msg.id === lastAssistantId;

        return (
          <motion.div
            key={msg.id}
            initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.24 }}
            className="flex items-start gap-3.5"
          >
            <AssistantMark />

            <div className="min-w-0 flex-1 pt-0.5">
              {msg.error ? (
                <div
                  role="alert"
                  className="rounded-2xl border border-rose-400/35 bg-rose-950/30 p-4 text-sm text-rose-100"
                >
                  <div className="flex items-start gap-2.5">
                    <AlertCircle
                      className="mt-0.5 h-5 w-5 shrink-0 text-rose-300"
                      aria-hidden="true"
                    />
                    <div className="min-w-0 flex-1">
                      <p className="font-semibold text-rose-100">
                        Permintaan belum berhasil diproses
                      </p>
                      <p className="mt-1 text-xs leading-relaxed text-rose-200/90">
                        {msg.error}
                      </p>
                      {msg.retryPayload && (
                        <button
                          type="button"
                          onClick={() => onRetry(msg)}
                          className="mt-3 inline-flex min-h-[38px] items-center gap-1.5 rounded-full border border-rose-300/40 bg-rose-500/15 px-4 py-1.5 text-xs font-medium text-rose-100 transition hover:bg-rose-500/25"
                        >
                          <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Coba lagi</span>
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <div>
                  {msg.valuation && (
                    <div className="mb-4">
                      <ValuationCard valuation={msg.valuation} />
                    </div>
                  )}

                  {msg.content && (
                    <div className="md-prose break-words">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          table: ({ children }) => (
                            <div className="my-3.5 overflow-x-auto rounded-2xl border border-white/[0.08] bg-[#1A1B1D]">
                              <table>{children}</table>
                            </div>
                          ),
                        }}
                      >
                        {msg.content}
                      </ReactMarkdown>
                    </div>
                  )}

                  {msg.matched_devices && msg.matched_devices.length > 0 && (
                    <div className="mt-4">
                      <p className="mb-2.5 text-xs font-medium text-[#9AA0A6]">
                        Perangkat dari katalog ({msg.matched_devices.length} unit)
                      </p>
                      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
                        {msg.matched_devices.map((device) => (
                          <DeviceCard key={device.device_id} device={device} />
                        ))}
                      </div>
                    </div>
                  )}

                  <SourceBadges
                    sourcesUsed={msg.sources_used}
                    toolsUsed={msg.tools_used}
                  />
                </div>
              )}

              {isLatestAssistant &&
                !isLoading &&
                !msg.error &&
                msg.follow_ups &&
                msg.follow_ups.length > 0 && (
                  <div
                    className="mt-4 flex flex-wrap gap-2"
                    aria-label="Saran pertanyaan lanjutan"
                  >
                    {msg.follow_ups.map((suggestion) => (
                      <button
                        key={suggestion}
                        type="button"
                        onClick={() => onFollowUpClick(suggestion)}
                        className="min-h-[38px] rounded-full border border-white/[0.1] bg-[#1E1F20] px-3.5 py-1.5 text-left text-xs font-medium text-[#C4C7C5] transition hover:border-white/[0.2] hover:bg-[#282A2C] hover:text-[#E3E3E3]"
                      >
                        {suggestion}
                      </button>
                    ))}
                  </div>
                )}
            </div>
          </motion.div>
        );
      })}

      {isLoading && (
        <div className="flex items-start gap-3.5" role="status" aria-busy="true">
          <AssistantMark thinking />
          <div className="flex items-center gap-2.5 pt-2 text-sm text-[#C4C7C5]">
            <span>Menganalisis katalog, ML, dan glosarium...</span>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
