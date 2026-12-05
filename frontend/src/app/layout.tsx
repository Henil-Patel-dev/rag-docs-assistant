import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RAG Docs Assistant — Grounded Search & Citations",
  description:
    "Hybrid pgvector + tsvector RRF search with verified inline citations and abstention.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
