"use client";

import { useEffect, useRef, useState } from "react";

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
const ABSTAIN_THRESHOLD = 0.62;

const SAMPLE_QUESTIONS = [
  "How long is parental leave for secondary caregivers?",
  "What is the on-call paging escalation policy?",
  "What are the public API availability and latency SLOs?",
  "What is the office Wi-Fi password?",
];

const INDEXED_CORPUS = [
  "api-guidelines.md",
  "code-review.md",
  "data-retention.md",
  "deployments.md",
  "expenses.md",
  "incident-response.md",
  "leave-policy.md",
  "on-call.md",
  "onboarding.md",
  "security.md",
  "service-levels.md",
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
  const [showCorpus, setShowCorpus] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const citationRefs = useRef<Record<number, HTMLButtonElement | null>>({});

  const isBusy = status === "retrieving" || status === "verifying";

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const inInput = target?.tagName === "INPUT" || target?.tagName === "TEXTAREA";
      if (e.key === "/" && !inInput) {
        e.preventDefault();
        inputRef.current?.focus();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  function focusCitation(num: number) {
    setSelectedCitation(num);
    citationRefs.current[num]?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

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
          onClick={() => focusCitation(num)}
          aria-pressed={active}
          className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-xs tabular-nums transition-colors duration-150 ${
            active
              ? "bg-[#c2410c] font-medium text-white"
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
      <header className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-[rgba(31,27,22,0.12)] pb-6">
        <div>
          <p className="font-mono text-[11px] text-[#c2410c]">
            Hybrid RRF · pgvector + tsvector · Citation verifier
          </p>
          <h1 className="font-display mt-1.5 text-3xl sm:text-4xl font-normal tracking-tight text-[#1f1b16]">
            RAG Docs Assistant
          </h1>
          <p className="mt-1.5 max-w-[60ch] text-sm text-[#5e554a]">
            11 engineering handbook docs indexed (leave, on-call, APIs, security, SLAs). Every claim cites a retrieved passage or abstains below {ABSTAIN_THRESHOLD} cosine similarity.{" "}
            <button
              type="button"
              onClick={() => setShowCorpus((v) => !v)}
              aria-expanded={showCorpus}
              className="font-mono text-xs text-[#9a3412] underline decoration-[#c2410c]/40 underline-offset-2 hover:text-[#c2410c]"
            >
              {showCorpus ? "Hide docs" : "View 11 docs"}
            </button>
          </p>
          {showCorpus && (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {INDEXED_CORPUS.map((doc) => (
                <span
                  key={doc}
                  className="rounded border border-[rgba(31,27,22,0.12)] bg-[#efe9df]/80 px-2 py-0.5 font-mono text-[11px] text-[#1f1b16]"
                >
                  {doc}
                </span>
              ))}
            </div>
          )}
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-flex items-center gap-2 rounded border border-[rgba(31,27,22,0.12)] bg-[#fdfbf7] px-3 py-1.5 font-mono text-xs tabular-nums text-[#1f1b16]">
            <span
              className={`h-2 w-2 rounded-full ${
                isBusy
                  ? "animate-pulse bg-[#c2410c]"
                  : status === "error"
                    ? "bg-amber-600"
                    : "bg-emerald-700"
              }`}
            />
            SSE: {status}
          </span>
        </div>
      </header>

      <form onSubmit={handleSubmit} className="mb-8 space-y-3">
        <label
          htmlFor="rag-question"
          className="block text-xs font-medium text-[#5e554a]"
        >
          Ask indexed documentation
        </label>
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <div className="relative flex-1">
            <input
              ref={inputRef}
              id="rag-question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a policy or engineering docs question"
              className="w-full rounded-lg border border-[rgba(31,27,22,0.14)] bg-[#fdfbf7] px-4 py-2.5 pr-10 text-sm text-[#1f1b16] placeholder:text-[#8c8173] transition-colors duration-150 focus:border-[#c2410c] focus:outline-none"
            />
            <kbd
              aria-hidden="true"
              className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 rounded border border-[rgba(31,27,22,0.14)] bg-[#efe9df] px-1.5 py-0.5 font-mono text-[10px] text-[#5e554a]"
            >
              /
            </kbd>
          </div>
          <button
            type="submit"
            disabled={isBusy || !question.trim()}
            className="shrink-0 rounded-lg bg-[#1f1b16] px-5 py-2.5 text-sm font-medium text-[#fdfbf7] transition-all duration-150 hover:bg-[#342e26] active:scale-[0.98] disabled:opacity-40"
          >
            {isBusy ? "Verifying..." : "Ask & Verify"}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-[#5e554a]">
          <span>Demos:</span>
          {SAMPLE_QUESTIONS.map((sample) => (
            <button
              key={sample}
              type="button"
              onClick={() => {
                setQuestion(sample);
                void executeQuery(sample);
              }}
              className="rounded border border-[rgba(31,27,22,0.12)] bg-[#efe9df]/70 px-2.5 py-1 text-left text-xs text-[#1f1b16] transition-colors duration-150 hover:border-[rgba(31,27,22,0.3)] hover:bg-[#efe9df]"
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

      <div className="grid gap-8 border-t border-[rgba(31,27,22,0.12)] pt-8 lg:grid-cols-12">
        <section className="rounded-lg border border-[rgba(31,27,22,0.1)] bg-[#fdfbf7] p-6 lg:col-span-7">
          <div className="mb-4 flex items-center justify-between gap-3 border-b border-[rgba(31,27,22,0.08)] pb-3">
            <h2 className="text-xs font-medium text-[#5e554a]">
              Verified response
            </h2>
            {result && (
              <span className="font-mono text-xs tabular-nums text-[#5e554a]">
                {result.provider} · attempts {result.attempts}
              </span>
            )}
          </div>

          {isBusy && !result ? (
            <div className="space-y-3" aria-busy="true">
              <div className="h-4 w-5/6 animate-pulse rounded bg-[#efe9df]" />
              <div className="h-4 w-4/6 animate-pulse rounded bg-[#efe9df]" />
              <div className="h-4 w-3/6 animate-pulse rounded bg-[#efe9df]" />
            </div>
          ) : result ? (
            <div className="max-w-[65ch] space-y-4">
              {result.abstained && (
                <div className="rounded border border-amber-700/25 bg-amber-50 px-3.5 py-2.5 font-mono text-xs text-amber-950">
                  Abstained ({result.reason ?? "insufficient_evidence"}) — refused to guess beyond retrieved chunks
                </div>
              )}
              <p className="text-[15px] leading-relaxed text-[#1f1b16]">
                {renderAnswerWithPills(result.answer)}
              </p>
            </div>
          ) : (
            <div className="space-y-2 py-4">
              <p className="text-sm font-medium text-[#1f1b16]">No verified response yet</p>
              <p className="text-sm text-[#5e554a]">
                Submit a question above to run hybrid retrieval and citation verification.
              </p>
            </div>
          )}
        </section>

        <aside className="lg:col-span-5 lg:border-l lg:border-[rgba(31,27,22,0.1)] lg:pl-6">
          <div className="mb-4 flex items-center justify-between border-b border-[rgba(31,27,22,0.08)] pb-3">
            <h2 className="text-xs font-medium text-[#5e554a]">
              Retrieved passages · {hits.length}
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
                <div key={item} className="rounded-lg border border-[rgba(31,27,22,0.08)] bg-[#fdfbf7] p-3.5 space-y-2">
                  <div className="h-3.5 w-36 animate-pulse rounded bg-[#efe9df]" />
                  <div className="h-3 w-full animate-pulse rounded bg-[#efe9df]" />
                  <div className="h-3 w-4/5 animate-pulse rounded bg-[#efe9df]" />
                </div>
              ))}
            </div>
          ) : hits.length === 0 ? (
            <p className="py-4 text-sm text-[#5e554a]">
              No matching passages were returned for this query.
            </p>
          ) : (
            <div className="space-y-3">
              {hits.map((hit, idx) => {
                const n = idx + 1;
                const isSelected = selectedCitation === n;
                const simPct = hit.similarity != null ? Math.min(100, Math.max(0, hit.similarity * 100)) : 0;
                const passesGate = (hit.similarity ?? 0) >= ABSTAIN_THRESHOLD;
                return (
                  <button
                    key={hit.chunk_id}
                    ref={(el) => {
                      citationRefs.current[n] = el;
                    }}
                    type="button"
                    onClick={() => setSelectedCitation(n)}
                    aria-pressed={isSelected}
                    className={`w-full rounded-lg border p-3.5 text-left transition-colors duration-150 ${
                      isSelected
                        ? "border-[#c2410c]/55 bg-[#c2410c]/[0.06]"
                        : "border-[rgba(31,27,22,0.1)] bg-[#fdfbf7] hover:border-[rgba(31,27,22,0.22)]"
                    }`}
                  >
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-xs font-medium text-[#9a3412]">
                        [{n}] {hit.source}
                      </span>
                      <span className="shrink-0 font-mono text-[11px] tabular-nums text-[#5e554a]">
                        RRF {hit.score.toFixed(4)}
                      </span>
                    </div>

                    <div className="mb-2 flex flex-wrap items-center gap-2 font-mono text-[10px] tabular-nums text-[#5e554a]">
                      {hit.ranks?.vector != null && (
                        <span className="rounded bg-[#efe9df] px-1.5 py-0.5">
                          Vector #{hit.ranks.vector}
                        </span>
                      )}
                      {hit.ranks?.keyword != null && (
                        <span className="rounded bg-[#efe9df] px-1.5 py-0.5">
                          Keyword #{hit.ranks.keyword}
                        </span>
                      )}
                      {hit.similarity != null && (
                        <span
                          className={`ml-auto ${
                            passesGate ? "text-emerald-800" : "text-amber-800"
                          }`}
                        >
                          sim {hit.similarity.toFixed(3)} / {ABSTAIN_THRESHOLD}
                        </span>
                      )}
                    </div>

                    {hit.similarity != null && (
                      <div className="relative mb-2 h-1 w-full overflow-hidden rounded-full bg-[#efe9df]">
                        <div
                          className={`h-full ${passesGate ? "bg-emerald-700" : "bg-amber-600"}`}
                          style={{ width: `${simPct}%` }}
                        />
                        <span
                          title={`Abstain gate ${ABSTAIN_THRESHOLD}`}
                          className="absolute top-0 bottom-0 w-px bg-[#1f1b16]/50"
                          style={{ left: `${ABSTAIN_THRESHOLD * 100}%` }}
                        />
                      </div>
                    )}

                    <p className="mb-1 truncate text-xs font-medium text-[#1f1b16]">
                      {hit.heading || "—"}
                    </p>
                    <p className="text-xs leading-relaxed text-[#5e554a]">{hit.content}</p>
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
