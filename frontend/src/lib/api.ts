const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Health = { status: "ok" } | { status: "error"; error: string };

export async function getHealth(): Promise<Health> {
  const response = await fetch(`${API_URL}/api/health`);
  return response.json();
}
