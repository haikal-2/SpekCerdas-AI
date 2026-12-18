import { useEffect } from "react";
import {
  Database,
  Menu,
  MessageSquare,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import type { ChatSession } from "../types";

interface SidebarProps {
  expanded: boolean;
  mobileOpen: boolean;
  sessions: ChatSession[];
  activeSessionId: string | null;
  totalDevices?: number;
  onToggleExpand: () => void;
  onCloseMobile: () => void;
  onNewChat: () => void;
  onSelectSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
  onOpenDatasetInfo: () => void;
}

export function Sidebar({
  expanded,
  mobileOpen,
  sessions,
  activeSessionId,
  totalDevices,
  onToggleExpand,
  onCloseMobile,
  onNewChat,
  onSelectSession,
  onDeleteSession,
  onOpenDatasetInfo,
}: SidebarProps) {
  useEffect(() => {
    if (!mobileOpen) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseMobile();
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [mobileOpen, onCloseMobile]);

  const renderInner = (isWide: boolean, isMobile: boolean) => (
    <div className="flex h-full flex-col justify-between bg-[#1E1F20] px-3 py-3.5 text-[#E3E3E3]">
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex items-center justify-between">
          <button
            type="button"
            onClick={isMobile ? onCloseMobile : onToggleExpand}
            aria-label={
              isMobile
                ? "Tutup menu navigasi"
                : expanded
                  ? "Ciutkan sidebar"
                  : "Perluas sidebar"
            }
            title={
              isMobile
                ? "Tutup menu"
                : expanded
                  ? "Ciutkan menu"
                  : "Perluas menu"
            }
            className="flex h-11 w-11 items-center justify-center rounded-full text-[#C4C7C5] transition hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          >
            {isMobile ? (
              <X className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" aria-hidden="true" />
            )}
          </button>
        </div>

        <div className="mt-4">
          <button
            type="button"
            onClick={() => {
              onNewChat();
              if (isMobile) onCloseMobile();
            }}
            aria-label="Chat baru"
            title="Chat baru"
            className={`flex min-h-[44px] items-center rounded-full text-sm font-medium transition ${
              isWide
                ? "w-full gap-3 bg-[#282A2C] px-4 text-[#E3E3E3] hover:bg-[#333537]"
                : "h-11 w-11 justify-center text-[#C4C7C5] hover:bg-[#2E3032] hover:text-[#E3E3E3]"
            }`}
          >
            <SquarePen className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
            {isWide && <span className="truncate">Chat baru</span>}
          </button>
        </div>

        {isWide && (
          <div className="mt-6 flex min-h-0 flex-1 flex-col">
            <p className="px-3 pb-2 text-xs font-medium text-[#9AA0A6]">
              Terbaru
            </p>
            <div className="flex-1 space-y-0.5 overflow-y-auto pr-1">
              {sessions.length === 0 ? (
                <p className="px-3 py-2 text-xs leading-relaxed text-[#9AA0A6]">
                  Belum ada percakapan tersimpan.
                </p>
              ) : (
                sessions.map((session) => {
                  const isCurrent = session.id === activeSessionId;
                  return (
                    <div
                      key={session.id}
                      className={`group flex items-center gap-1 rounded-full pr-1 transition ${
                        isCurrent
                          ? "bg-[#004A77]/45 text-[#C2E7FF]"
                          : "text-[#C4C7C5] hover:bg-[#282A2C] hover:text-[#E3E3E3]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          onSelectSession(session.id);
                          if (isMobile) onCloseMobile();
                        }}
                        className="flex min-h-[40px] min-w-0 flex-1 items-center gap-2.5 rounded-full px-3 text-left text-[13px]"
                        title={session.title}
                      >
                        <MessageSquare
                          className="h-4 w-4 shrink-0 opacity-75"
                          aria-hidden="true"
                        />
                        <span className="truncate">{session.title}</span>
                      </button>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteSession(session.id);
                        }}
                        aria-label={`Hapus percakapan ${session.title}`}
                        title="Hapus percakapan"
                        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-[#9AA0A6] opacity-70 transition hover:bg-[#333537] hover:text-[#E3E3E3] sm:opacity-0 sm:group-hover:opacity-100 sm:focus-visible:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>

      <div className="mt-3 space-y-1 border-t border-white/[0.06] pt-3">
        <button
          type="button"
          onClick={() => {
            onOpenDatasetInfo();
            if (isMobile) onCloseMobile();
          }}
          aria-label="Info Dataset dan Arsitektur"
          title="Info Dataset & Model"
          className={`flex min-h-[44px] items-center rounded-full text-sm transition ${
            isWide
              ? "w-full gap-3 px-3 text-[#C4C7C5] hover:bg-[#282A2C] hover:text-[#E3E3E3]"
              : "h-11 w-11 justify-center text-[#C4C7C5] hover:bg-[#2E3032] hover:text-[#E3E3E3]"
          }`}
        >
          <Database className="h-[18px] w-[18px] shrink-0" aria-hidden="true" />
          {isWide && <span className="truncate">Info Dataset &amp; Model</span>}
        </button>

        {isWide && (
          <div className="flex items-center gap-2 px-3 pt-1.5 text-[11px] text-[#9AA0A6]">
            <img
              src="/logo.png"
              alt=""
              aria-hidden="true"
              className="h-4 w-4 shrink-0 object-contain opacity-90"
            />
            <span>
              SpekCerdas AI{totalDevices ? ` · ${totalDevices} perangkat` : ""}
            </span>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <>
      <aside
        aria-label="Navigasi samping"
        className={`hidden shrink-0 border-r border-white/[0.06] transition-[width] duration-200 ease-out md:block ${
          expanded ? "w-[272px]" : "w-[68px]"
        }`}
      >
        <div className="sticky top-0 h-[100dvh]">{renderInner(expanded, false)}</div>
      </aside>

      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex bg-black/60 md:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Menu navigasi"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onCloseMobile();
          }}
        >
          <div className="h-full w-[280px] max-w-[85vw] border-r border-white/[0.08] shadow-2xl">
            {renderInner(true, true)}
          </div>
        </div>
      )}
    </>
  );
}
