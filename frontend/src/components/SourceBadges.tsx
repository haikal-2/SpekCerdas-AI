import {
  BookOpenText,
  Cpu,
  Database,
  TrendingUp,
  Wrench,
} from "lucide-react";

interface SourceBadgesProps {
  sourcesUsed?: string[];
  toolsUsed?: string[];
}

function getSourceIcon(source: string) {
  const lower = source.toLowerCase();
  if (lower.includes("csv") || lower.includes("katalog") || lower.includes("spesifikasi")) {
    return Database;
  }
  if (lower.includes("ml") || lower.includes("regresi")) {
    return TrendingUp;
  }
  if (lower.includes("rag") || lower.includes("pdf") || lower.includes("glosarium")) {
    return BookOpenText;
  }
  if (lower.includes("function")) {
    return Cpu;
  }
  return Database;
}

export function SourceBadges({ sourcesUsed = [], toolsUsed = [] }: SourceBadgesProps) {
  const cleanSources = Array.from(new Set(sourcesUsed.filter(Boolean)));
  const cleanTools = Array.from(new Set(toolsUsed.filter(Boolean)));

  if (cleanSources.length === 0 && cleanTools.length === 0) {
    return null;
  }

  return (
    <div className="mt-3.5 flex flex-wrap items-center gap-1.5 border-t border-white/[0.06] pt-2.5">
      {cleanSources.map((source) => {
        const Icon = getSourceIcon(source);
        return (
          <span
            key={source}
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#1E1F20] px-2.5 py-1 text-[11px] font-medium text-[#C4C7C5]"
          >
            <Icon className="h-3 w-3 shrink-0 text-[#A8C7FA]" aria-hidden="true" />
            <span>{source}</span>
          </span>
        );
      })}

      {cleanTools.map((tool) => (
        <span
          key={tool}
          className="inline-flex items-center gap-1 rounded-full bg-[#252628] px-2.5 py-1 font-mono text-[11px] text-[#9AA0A6]"
          title={`Tool LangChain: ${tool}`}
        >
          <Wrench className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span>{tool}</span>
        </span>
      ))}
    </div>
  );
}
