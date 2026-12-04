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

const SAMPLE_DEMO: { hits: Hit[]; answer: AskPayload } = {
  hits: [
    {
      chunk_id: 14,
      source: "leave-policy.md",
      heading: "Leave policy > Parental leave",
      content: "Primary caregivers receive 20 weeks of paid leave; secondary caregivers receive 6 weeks within 12 months.",
      score: 0.032787,
      similarity: 0.8421,
      ranks: { vector: 1, keyword: 1 },
    },
    {
      chunk_id: 15,
      source: "leave-policy.md",
      heading: "Leave policy > Sick leave",
      content: "A doctor's note is required after 3 consecutive working days of sick leave.",
      score: 0.016129,
      similarity: 0.674,
      ranks: { vector: 3 },
    },
  ],
  answer: {
    question: "How long is parental leave for secondary caregivers?",
    provider: "demo-snapshot",
    answer: "Secondary caregivers receive 6 weeks of paid parental leave within 12 months [1].",
    abstained: false,
    reason: null,
    citations: [{ n: 1, chunk_id: 14, source: "leave-policy.md", heading: "Leave policy > Parental leave" }],
    sources: [{ n: 1, chunk_id: 14, source: "leave-policy.md", heading: "Leave policy > Parental leave" }],
    attempts: 1,
  },
};

export default function HomePage() {
  const [question, setQuestion] = useState("How long is parental leave for secondary caregivers?");
  const [status, setStatus] = useState<string>("idle");
  const [hits, setHits] = useState<Hit[]>(SAMPLE_DEMO.hits);
  const [result, setResult] = useState<AskPayload | null>(SAMPLE_DEMO.answer);
  const [selectedCitation, setSelectedCitation] = useState<number | null>(1);
  const [error, setError] = useState<string | null>(null);

  async function runStream(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim()) return;
    setError(null);
    setStatus("retrieving");
    setHits([]);
    setResult(null);
    setSelectedCitation(null);

    try {
      const res = await fetch(`${API_BASE}/ask/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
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
            setError(data.detail ?? "Provider error");
            setStatus("error");
          }
        }
      }
    } catch (err) {
      setError(
        `Backend unreachable at ${API_BASE} (${err instanceof Error ? err.message : "network error"}). Showing local demo snapshot.`
      );
      setHits(SAMPLE_DEMO.hits);
      setResult(SAMPLE_DEMO.answer);
      setSelectedCitation(1);
      setStatus("idle");
    }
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
          className={`mx-0.5 inline-flex items-center rounded px-1.5 py-0.5 font-mono text-xs transition ${
            active
              ? "bg-emerald-500 text-zinc-950 font-semibold"
              : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/25"
          }`}
        >
          [{num}]
        </button>
      );
    });
  }

  return (
    <main className="mx-auto max-w-6xl px-6 py-10">
      <header className="mb-8 flex flex-wrap items-center justify-between gap-4 border-b border-zinc-800 pb-6">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-emerald-400">
            Hybrid RRF · pgvector + tsvector · Citation Verifier
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-white">
            RAG Docs Assistant
          </h1>
        </div>
        <span className="rounded-full border border-zinc-700 bg-zinc-900 px-3 py-1 font-mono text-xs text-zinc-300">
          SSE Stream: {status}
        </span>
      </header>

      <form onSubmit={runStream} className="mb-6 flex gap-3">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about the indexed docs..."
          className="flex-1 rounded-xl border border-zinc-800 bg-zinc-900 px-4 py-3 text-sm text-zinc-100 outline-none focus:border-emerald-500"
        />
        <button
          type="submit"
          className="rounded-xl bg-emerald-500 px-5 py-3 text-sm font-medium text-zinc-950 hover:bg-emerald-400"
        >
          Ask &amp; Verify
        </button>
      </form>

      {error && (
        <div className="mb-6 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          {error}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <section className="lg:col-span-7 rounded-2xl border border-zinc-800 bg-zinc-950 p-6">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-mono text-xs uppercase tracking-wider text-zinc-400">
              Verified Response
            </h2>
            {result && (
              <span className="font-mono text-xs text-zinc-500">
                provider={result.provider} · attempts={result.attempts}
              </span>
            )}
          </div>

          {result ? (
            <div className="space-y-4">
              {result.abstained && (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 font-mono text-xs text-amber-300">
                  ABSTAINED ({result.reason ?? "insufficient_evidence"}) — Refused to guess beyond retrieved chunks
                </div>
              )}
              <p className="text-base leading-relaxed text-zinc-100">
                {renderAnswerWithPills(result.answer)}
              </p>
            </div>
          ) : (
            <p className="text-sm text-zinc-500">Submit a question to stream retrieval and verified citations.</p>
          )}
        </section>

        <aside className="lg:col-span-5 rounded-2xl border border-zinc-800 bg-zinc-950 p-6">
          <h2 className="mb-4 font-mono text-xs uppercase tracking-wider text-zinc-400">
            Citation Drawer ({hits.length} Retrieved Passages)
          </h2>
          <div className="space-y-3">
            {hits.map((hit, idx) => {
              const n = idx + 1;
              const isSelected = selectedCitation === n;
              return (
                <div
                  key={hit.chunk_id}
                  onClick={() => setSelectedCitation(n)}
                  className={`cursor-pointer rounded-xl border p-3.5 transition ${
                    isSelected
                      ? "border-emerald-500/60 bg-emerald-500/10"
                      : "border-zinc-800 bg-zinc-900/50 hover:border-zinc-700"
                  }`}
                >
                  <div className="mb-1.5 flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-emerald-400">
                      [{n}] {hit.source}
                    </span>
                    <span className="font-mono text-[11px] text-zinc-400">
                      sim={hit.similarity ?? "n/a"} · rrf={hit.score.toFixed(4)}
                    </span>
                  </div>
                  <p className="mb-1 text-xs font-medium text-zinc-300">{hit.heading}</p>
                  <p className="text-xs leading-relaxed text-zinc-400">{hit.content}</p>
                </div>
              );
            })}
          </div>
        </aside>
      </div>
    </main>
  );
}
