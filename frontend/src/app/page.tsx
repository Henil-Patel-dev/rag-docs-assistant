"use client";

import { useState } from "react";

interface Hit {
  chunk_id: number;
  source: string;
  heading: string;
  content: string;
  score: number;
  similarity: number | null;
  ranks: Record<string, number>;
}

interface Citation {
  n: number;
  chunk_id: number;
  source: string;
  heading: string;
}

interface AskPayload {
  question: string;
  provider: string;
  answer: string;
  abstained: boolean;
  reason: string | null;
  citations: Citation[];
  sources: Citation[];
  attempts: number;
}

const API_BASE = process.env.NEXT_PUBLIC_RAG_API_URL ?? "http://localhost:8000";

const SAMPLE_QUESTIONS = [
  "How long is parental leave for secondary caregivers?",
  "What is the on-call paging SLA?",
  "What are the API rate-limit and pagination rules?",
  "What is the office Wi-Fi password?",
];

const SAMPLE_DEMO: { hits: Hit[]; answer: AskPayload } = {
  hits: [
    {
      chunk_id: 14,
      source: "leave-policy.md",
      heading: "Leave policy > Parental leave",
      content:
        "Primary caregivers receive 20 weeks of paid leave; secondary caregivers receive 6 weeks within 12 months.",
      score: 0.032787,
      similarity: 0.8421,
      ranks: { vector: 1, keyword: 1 },
    },
    {
      chunk_id: 15,
      source: "leave-policy.md",
      heading: "Leave policy > Sick leave",
      content:
        "A doctor's note is required after 3 consecutive working days of sick leave.",
      score: 0.016129,
      similarity: 0.674,
      ranks: { vector: 3 },
    },
  ],
  answer: {
    question: "How long is parental leave for secondary caregivers?",
    provider: "demo-snapshot",
    answer:
      "Secondary caregivers receive 6 weeks of paid parental leave within 12 months [1].",
    abstained: false,
    reason: null,
    citations: [
      {
        n: 1,
        chunk_id: 14,
        source: "leave-policy.md",
        heading: "Leave policy > Parental leave",
      },
    ],
    sources: [
      {
        n: 1,
        chunk_id: 14,
        source: "leave-policy.md",
        heading: "Leave policy > Parental leave",
      },
    ],
    attempts: 1,
  },
};

export default function HomePage() {
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [status, setStatus] = useState<"idle" | "retrieving" | "verifying" | "done" | "error">("idle");
  const [hits, setHits] = useState<Hit[]>(SAMPLE_DEMO.hits);
  const [result, setResult] = useState<AskPayload | null>(SAMPLE_DEMO.answer);
  const [selectedCitation, setSelectedCitation] = useState<number | null>(1);
  const [error, setError] = useState<string | null>(null);

  const isBusy = status === "retrieving" || status === "verifying";

  async function executeQuery(queryText: string) {
    const trimmed = queryText.trim();
    if (!trimmed) return;

    setError(null);
    setStatus("retrieving");
    setHits([]);
    setResult(null);
    setSelectedCitation(null);

    try {
      const res = await fetch(`${API_BASE}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed }),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() ?? "";

        for (const block of blocks) {
          const eventMatch = block.match(/^event:\s*(.+)$/m);
          const dataMatch = block.match(/^data:\s*(.+)$/m);
          if (!eventMatch || !dataMatch) continue;
          const ev = eventMatch[1].trim();
          const data = JSON.parse(dataMatch[1]);
          if (ev === "retrieval") {
            setHits(data.hits ?? []);
            setStatus("verifying");
          } else if (ev === "answer") {
            setResult(data);
            setSelectedCitation(data.citations?.[0]?.n ?? null);
            setStatus("done");
          } else if (ev === "error") {
            setError(data.detail ?? "Provider returned an error.");
            setStatus("error");
          }
        }
      }
    } catch (err) {
      setError(
        `Could not reach ${API_BASE} (${err instanceof Error ? err.message : "network error"}). Showing cached sample snapshot below.`
      );
      setHits(SAMPLE_DEMO.hits);
      setResult(SAMPLE_DEMO.answer);
      setSelectedCitation(1);
      setStatus("error");
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void executeQuery(question);
  }

  function handleResetDemo() {
    setError(null);
    setQuestion(SAMPLE_QUESTIONS[0]);
    setHits(SAMPLE_DEMO.hits);
    setResult(SAMPLE_DEMO.answer);
    setSelectedCitation(1);
    setStatus("idle");
  }

  function renderAnswerWithPills(text: string) {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const m = part.match(/^\[(\d+)\]$/);
      if (!m) return <span key={idx}>{part}</span>;
      const num = Number(m[1]);
      const active = selectedCitation === num;
      return (
        <button
          key={idx}
          type="button"
          onClick={() => setSelectedCitation(num)}
          aria-pressed={active}
          className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-xs tabular-nums transition-colors duration-150 ${
            active
              ? "bg-[#c2410c] font-semibold text-white"
              : "border border-[#c2410c]/25 bg-[#c2410c]/10 text-[#9a3412] hover:bg-[#c2410c]/20"
          }`}
        >
          [{num}]
        </button>
      );
    });
  }

  return (
    <main className="mx-auto max-w-6xl px-5 py-8 sm:px-8 sm:py-10">
      <header className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-black/10 pb-6">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-widest text-[#c2410c]">
            Hybrid RRF · pgvector + tsvector · Citation verifier
          </p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-zinc-900">
            RAG Docs Assistant
          </h1>
          <p className="mt-1 text-xs text-zinc-600">
            11 engineering handbook docs indexed (leave, on-call, APIs, security, SLAs) — answers cite sources or abstain.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-2 rounded-md border border-black/10 bg-white px-3 py-1.5 font-mono text-xs tabular-nums text-zinc-700">
            <span
              className={`h-2 w-2 rounded-full ${
                isBusy
                  ? "animate-pulse bg-[#c2410c]"
                  : status === "error"
                    ? "bg-amber-600"
                    : "bg-emerald-600"
              }`}
            />
            SSE: {status}
          </span>
        </div>
      </header>

      <form onSubmit={handleSubmit} className="mb-6 space-y-2.5">
        <label
          htmlFor="rag-question"
          className="block font-mono text-[11px] font-medium uppercase tracking-wider text-zinc-600"
        >
          Ask indexed documentation
        </label>
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <input
            id="rag-question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a policy or engineering docs question..."
            className="flex-1 rounded-lg border border-black/12 bg-white px-4 py-2.5 text-sm text-zinc-900 placeholder:text-zinc-400 transition-colors duration-150 focus:border-[#c2410c] focus:outline-none"
          />
          <button
            type="submit"
            disabled={isBusy || !question.trim()}
            className="shrink-0 rounded-lg bg-zinc-900 px-5 py-2.5 text-sm font-medium text-white transition-all duration-150 hover:bg-zinc-800 active:scale-[0.98] disabled:opacity-40"
          >
            {isBusy ? "Verifying..." : "Ask & Verify"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-600">
          <span>Demos:</span>
          {SAMPLE_QUESTIONS.map((sample) => (
            <button
              key={sample}
              type="button"
              onClick={() => {
                setQuestion(sample);
                void executeQuery(sample);
              }}
              className="rounded border border-black/10 bg-[#f3f1eb] px-2.5 py-1 text-left text-xs text-zinc-700 transition-colors duration-150 hover:border-black/25 hover:text-zinc-900"
            >
              {sample}
            </button>
          ))}
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-700/25 bg-amber-50 px-4 py-3 text-xs text-amber-950"
        >
          <span>{error}</span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void executeQuery(question)}
              className="rounded border border-amber-800/30 bg-white px-2.5 py-1 font-medium text-amber-950 transition-colors duration-150 hover:bg-amber-100"
            >
              Retry
            </button>
            <button
              type="button"
              onClick={() => setError(null)}
              className="px-2 py-1 text-amber-800 hover:text-amber-950"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <section className="rounded-xl border border-black/10 bg-white p-6 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between gap-3 border-b border-black/8 pb-3">
            <h2 className="font-mono text-xs font-medium uppercase tracking-wider text-zinc-600">
              Verified Response
            </h2>
            {result && (
              <span className="font-mono text-xs tabular-nums text-zinc-500">
                provider={result.provider} · attempts={result.attempts}
              </span>
            )}
          </div>

          {isBusy && !result ? (
            <div className="space-y-3" aria-busy="true">
              <div className="h-4 w-5/6 animate-pulse rounded bg-[#f3f1eb]" />
              <div className="h-4 w-4/6 animate-pulse rounded bg-[#f3f1eb]" />
              <div className="h-4 w-3/6 animate-pulse rounded bg-[#f3f1eb]" />
            </div>
          ) : result ? (
            <div className="max-w-[65ch] space-y-4">
              {result.abstained && (
                <div className="rounded-lg border border-amber-700/25 bg-amber-50 px-3.5 py-2.5 font-mono text-xs text-amber-950">
                  ABSTAINED ({result.reason ?? "insufficient_evidence"}) — Refused to guess beyond retrieved chunks
                </div>
              )}
              <p className="text-[15px] leading-relaxed text-zinc-900">
                {renderAnswerWithPills(result.answer)}
              </p>
            </div>
          ) : (
            <div className="space-y-2 py-4">
              <p className="text-sm font-medium text-zinc-800">No verified response yet</p>
              <p className="text-sm text-zinc-600">
                Submit a question above to run hybrid retrieval and citation verification.
              </p>
            </div>
          )}
        </section>

        <aside className="rounded-xl border border-black/10 bg-white p-6 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between border-b border-black/8 pb-3">
            <h2 className="font-mono text-xs font-medium uppercase tracking-wider text-zinc-600">
              Citation Drawer ({hits.length})
            </h2>
            {hits.length === 0 && !isBusy && (
              <button
                type="button"
                onClick={handleResetDemo}
                className="text-xs font-medium text-[#c2410c] hover:underline"
              >
                Load sample snapshot
              </button>
            )}
          </div>

          {status === "retrieving" && hits.length === 0 ? (
            <div className="space-y-3" aria-busy="true">
              {[1, 2].map((item) => (
                <div key={item} className="rounded-lg border border-black/8 bg-[#faf9f5] p-3.5 space-y-2">
                  <div className="h-3.5 w-36 animate-pulse rounded bg-[#e9e5dc]" />
                  <div className="h-3 w-full animate-pulse rounded bg-[#e9e5dc]" />
                  <div className="h-3 w-4/5 animate-pulse rounded bg-[#e9e5dc]" />
                </div>
              ))}
            </div>
          ) : hits.length === 0 ? (
            <p className="py-4 text-sm text-zinc-600">
              No matching passages were returned for this query.
            </p>
          ) : (
            <div className="space-y-3">
              {hits.map((hit, idx) => {
                const n = idx + 1;
                const isSelected = selectedCitation === n;
                return (
                  <button
                    key={hit.chunk_id}
                    type="button"
                    onClick={() => setSelectedCitation(n)}
                    aria-pressed={isSelected}
                    className={`w-full rounded-lg border p-3.5 text-left transition-colors duration-150 ${
                      isSelected
                        ? "border-[#c2410c]/50 bg-[#c2410c]/[0.06]"
                        : "border-black/10 bg-[#faf9f5] hover:border-black/20"
                    }`}
                  >
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-semibold text-[#9a3412]">
                        [{n}] {hit.source}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] tabular-nums text-zinc-600">
                        sim={hit.similarity != null ? hit.similarity.toFixed(3) : "—"} · rrf={hit.score.toFixed(4)}
                      </span>
                    </div>
                    <p className="mb-1 truncate text-xs font-medium text-zinc-900">
                      {hit.heading || "—"}
                    </p>
                    <p className="text-xs leading-relaxed text-zinc-700">{hit.content}</p>
                  </button>
                );
              })}
            </div>
          )}
        </aside>
      </div>
    </main>
  );
}
