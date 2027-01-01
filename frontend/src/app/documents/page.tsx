import type { Metadata } from "next";
import Documents from "@/components/documents/Documents";

export const metadata: Metadata = { title: "Documents · Story RAG" };

export default function DocumentsPage() {
  return <Documents />;
}
