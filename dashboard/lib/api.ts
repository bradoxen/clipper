export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000").replace(/\/+$/, "");

export const CLIP_STATUSES = [
  "candidate",
  "ai_rejected",
  "ai_passed",
  "rendered",
  "approved",
  "rejected",
  "scheduled",
  "published",
] as const;

export type ClipStatus = (typeof CLIP_STATUSES)[number];

export interface Clip {
  id: number;
  status: ClipStatus;
  streamer: string | null;
  stream_title: string | null;
  stream_video_id: string | null;
  ai_score: number | null;
  category: string | null;
  hook: string | null;
  title: string | null;
  description: string | null;
  transcript: string | null;
  start_s: number;
  end_s: number;
  length_s: number;
  clip_start_s: number | null;
  clip_end_s: number | null;
  video_url: string | null;
  rendering: boolean;
  render_error: string | null;
}

export interface ScheduledUpload {
  upload_id: number;
  candidate_id: number;
  title: string | null;
  hook: string | null;
  publish_at: string;
  status: string;
  yt_video_id: string | null;
}

export type StatusCounts = Record<ClipStatus, number>;

export interface ClipEdit {
  title?: string;
  hook?: string;
  description?: string;
}

interface ValidationIssue {
  loc?: (string | number)[];
  msg?: string;
}

async function errorMessage(response: Response): Promise<string> {
  try {
    const body: { detail?: string | ValidationIssue[] } = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail.map((issue) => `${issue.loc?.at(-1) ?? "input"}: ${issue.msg ?? "invalid"}`).join("; ");
    }
  } catch {
    // The body was not JSON; fall back to the status line.
  }
  return `${response.status} ${response.statusText}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
    cache: "no-store",
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json() as Promise<T>;
}

export function mediaUrl(clip: Clip): string | null {
  return clip.video_url ? `${API_BASE}${clip.video_url}` : null;
}

export const api = {
  listClips: (status: ClipStatus) => request<Clip[]>(`/clips?status=${status}`),
  getClip: (id: number) => request<Clip>(`/clips/${id}`),
  approve: (id: number) => request<Clip>(`/clips/${id}/approve`, { method: "POST" }),
  reject: (id: number) => request<Clip>(`/clips/${id}/reject`, { method: "POST" }),
  edit: (id: number, edit: ClipEdit) =>
    request<Clip>(`/clips/${id}`, { method: "PATCH", body: JSON.stringify(edit) }),
  retrim: (id: number, startDelta: number, endDelta: number) =>
    request<Clip>(`/clips/${id}/retrim`, {
      method: "POST",
      body: JSON.stringify({ start_delta: startDelta, end_delta: endDelta }),
    }),
  schedule: () => request<ScheduledUpload[]>("/schedule"),
  stats: () => request<StatusCounts>("/stats"),
};

export const STATS_CHANGED_EVENT = "clipper:stats-changed";

export function announceStatsChanged(): void {
  window.dispatchEvent(new Event(STATS_CHANGED_EVENT));
}

export function formatClock(totalSeconds: number): string {
  const seconds = Math.max(0, totalSeconds);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = (seconds % 60).toFixed(1).padStart(4, "0");
  const mm = String(minutes).padStart(2, "0");
  return hours > 0 ? `${hours}:${mm}:${rest}` : `${mm}:${rest}`;
}
