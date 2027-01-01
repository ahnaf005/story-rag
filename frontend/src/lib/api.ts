const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
/** Keep in step with the backend's MAX_UPLOAD_MB, which has the final say. */
export const MAX_UPLOAD_MB = Number(process.env.NEXT_PUBLIC_MAX_UPLOAD_MB ?? 10);

const UNREACHABLE = "Can't reach the server. Is the backend running?";

export type Collection = "stories" | "uploads";
export type Status = "pending" | "processing" | "ready" | "failed";

export interface DocumentInfo {
  id: string;
  title: string;
  collection: Collection;
  source_type: string;
  filename: string;
  status: Status;
  error: string | null;
  page_count: number | null;
  chunk_count: number;
  created_at: string;
}

export interface Chunk {
  chunk_index: number;
  text: string;
  page_start: number | null;
  page_end: number | null;
  has_embedding: boolean;
}

export interface DocumentDetail extends DocumentInfo {
  chunks: Chunk[];
}

export interface Section {
  n: number;
  document_id: string;
  title: string;
  collection: Collection;
  page_start: number | null;
  page_end: number | null;
  chunk_index: number;
  similarity: number;
  text: string;
}

export interface ChatAnswer {
  answer: string;
  sections: Section[];
  low_confidence: boolean;
}

export interface Scope {
  collection: Collection | "all";
  plot?: number;
  model?: string;
  document_id?: string;
}

export interface StoryFilters {
  plots: number[];
  models: string[];
}

export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}

/** The backend sends `detail` as text, or as a list when a field is invalid. */
function detailOf(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" ? detail : `The request failed (${status}).`;
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api${path}`, init);
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (!response.ok) {
    throw new Error(detailOf(await response.json().catch(() => null), response.status));
  }
  return response;
}

export async function askQuestion(
  question: string,
  scope: Scope,
  history: Turn[],
): Promise<ChatAnswer> {
  const response = await request("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, ...scope, history }),
  });
  return response.json();
}

export async function getStoryFilters(): Promise<StoryFilters> {
  return (await request("/story-filters")).json();
}

export async function listDocuments(): Promise<DocumentInfo[]> {
  return (await request("/documents")).json();
}

export async function getDocument(id: string): Promise<DocumentDetail> {
  return (await request(`/documents/${id}`)).json();
}

export async function deleteDocument(id: string): Promise<void> {
  await request(`/documents/${id}`, { method: "DELETE" });
}

/** Uses XMLHttpRequest because fetch can't report upload progress. */
export function uploadDocument(file: File, onProgress: (percent: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/documents`);
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress((event.loaded / event.total) * 100);
    };
    xhr.onload = () =>
      xhr.status === 202 ? resolve() : reject(new Error(detailOf(xhr.response, xhr.status)));
    xhr.onerror = () => reject(new Error(UNREACHABLE));
    xhr.send(form);
  });
}

export function locationOf(
  part: Pick<Chunk, "page_start" | "page_end" | "chunk_index">,
): string {
  if (part.page_start === null) return `section ${part.chunk_index + 1}`;
  return part.page_start === part.page_end
    ? `page ${part.page_start}`
    : `pages ${part.page_start}–${part.page_end}`;
}
