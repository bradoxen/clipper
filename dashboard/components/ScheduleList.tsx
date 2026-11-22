"use client";

import { useEffect, useState } from "react";
import { api, type ScheduledUpload } from "@/lib/api";

const KARACHI_TIME = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Karachi",
  weekday: "short",
  day: "numeric",
  month: "short",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

export default function ScheduleList() {
  const [uploads, setUploads] = useState<ScheduledUpload[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .schedule()
      .then(setUploads)
      .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
  }, []);

  if (error) return <p className="text-rose-400">Could not load the schedule: {error}</p>;
  if (!uploads) return <p className="text-neutral-400">Loading schedule…</p>;

  return (
    <section className="flex flex-col gap-4">
      <h1 className="text-lg font-semibold">Upcoming uploads · times in Pakistan (PKT, Asia/Karachi)</h1>
      {uploads.length === 0 ? (
        <p className="text-neutral-400">Nothing is scheduled.</p>
      ) : (
        <ul className="divide-y divide-white/10 rounded-xl border border-white/10">
          {uploads.map((upload) => (
            <li key={upload.upload_id} className="flex flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3 text-sm">
              <time dateTime={upload.publish_at} className="w-56 font-mono tabular-nums text-amber-300">
                {KARACHI_TIME.format(new Date(upload.publish_at))} PKT
              </time>
              <span className="flex-1 min-w-48">
                {upload.title ?? "Untitled"}
                <span className="ml-2 text-xs text-neutral-500">clip #{upload.candidate_id}</span>
              </span>
              <span className="rounded bg-white/10 px-2 py-0.5 text-xs text-neutral-300">{upload.status}</span>
              {upload.yt_video_id && (
                <a
                  href={`https://www.youtube.com/watch?v=${upload.yt_video_id}`}
                  target="_blank"
                  rel="noreferrer"
                  className="text-xs text-sky-400 hover:underline"
                >
                  YouTube
                </a>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
