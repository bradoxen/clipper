"use client";

import { useEffect, useRef, useState } from "react";
import { type Clip, type ClipEdit, formatClock, mediaUrl } from "@/lib/api";

const TRIM_STEP_S = 2;

export interface ClipActions {
  approve: (clip: Clip) => void;
  reject: (clip: Clip) => void;
  edit: (clip: Clip, edit: ClipEdit) => Promise<boolean>;
  retrim: (clip: Clip, startDelta: number, endDelta: number) => void;
}

interface ClipCardProps {
  clip: Clip;
  selected: boolean;
  busy: boolean;
  error: string | null;
  actions: ClipActions;
  onSelect: () => void;
}

function scoreStyle(score: number | null): string {
  if (score === null) return "bg-neutral-700 text-neutral-200";
  if (score >= 8) return "bg-emerald-500 text-black";
  if (score >= 6) return "bg-amber-400 text-black";
  return "bg-rose-500 text-white";
}

const STATUS_PILL: Record<string, string> = {
  rendered: "bg-sky-500/15 text-sky-300",
  approved: "bg-emerald-500/15 text-emerald-300",
  rejected: "bg-rose-500/15 text-rose-300",
};

const FIELD_CLASS =
  "w-full rounded-md bg-white/5 border border-white/10 px-2 py-1 text-sm focus:outline-none focus:border-sky-400";

export default function ClipCard({ clip, selected, busy, error, actions, onSelect }: ClipCardProps) {
  const cardRef = useRef<HTMLElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [hovered, setHovered] = useState(false);
  const [renderedLength, setRenderedLength] = useState<number | null>(null);
  const [title, setTitle] = useState(clip.title ?? "");
  const [hook, setHook] = useState(clip.hook ?? "");
  const [description, setDescription] = useState(clip.description ?? "");

  // While re-rendering, drop the video so Windows can replace the file it reads from.
  const source = clip.rendering ? null : mediaUrl(clip);
  const playing = (hovered || selected) && source !== null;
  const dirty =
    title !== (clip.title ?? "") || hook !== (clip.hook ?? "") || description !== (clip.description ?? "");
  const decided = clip.status !== "rendered";
  const locked = busy || clip.rendering;

  useEffect(() => {
    if (selected) cardRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [selected]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (playing) video.play().catch(() => undefined);
    else video.pause();
  }, [playing, source]);

  const save = async () => {
    const edit: ClipEdit = {};
    if (title !== (clip.title ?? "")) edit.title = title;
    if (hook !== (clip.hook ?? "")) edit.hook = hook;
    if (description !== (clip.description ?? "")) edit.description = description;
    await actions.edit(clip, edit);
  };

  const trimButtons: [string, number, number][] = [
    [`Start −${TRIM_STEP_S}s`, -TRIM_STEP_S, 0],
    [`Start +${TRIM_STEP_S}s`, TRIM_STEP_S, 0],
    [`End −${TRIM_STEP_S}s`, 0, -TRIM_STEP_S],
    [`End +${TRIM_STEP_S}s`, 0, TRIM_STEP_S],
  ];

  return (
    <article
      ref={cardRef}
      onClick={onSelect}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={`flex flex-col rounded-xl border bg-white/[0.03] overflow-hidden transition ${
        selected ? "border-sky-400 ring-2 ring-sky-400/40" : "border-white/10"
      } ${decided ? "opacity-60" : ""}`}
    >
      <div className="relative aspect-[9/16] bg-black">
        {source ? (
          <video
            ref={videoRef}
            src={source}
            muted
            loop
            playsInline
            controls
            preload="metadata"
            onLoadedMetadata={(event) => setRenderedLength(event.currentTarget.duration)}
            className="absolute inset-0 h-full w-full object-contain"
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center text-sm text-neutral-400">
            {clip.rendering ? "Re-rendering…" : "No video"}
          </div>
        )}
        <span
          className={`absolute top-2 left-2 rounded-md px-2 py-0.5 text-sm font-bold tabular-nums ${scoreStyle(
            clip.ai_score,
          )}`}
        >
          {clip.ai_score ?? "–"}
        </span>
        <span className="absolute top-2 right-2 rounded-md bg-black/70 px-2 py-0.5 text-xs text-neutral-300">
          #{clip.id}
        </span>
      </div>

      <div className="flex flex-col gap-2 p-3 text-sm">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {clip.category && (
            <span className="rounded bg-violet-500/15 px-2 py-0.5 text-violet-300">{clip.category}</span>
          )}
          <span className={`rounded px-2 py-0.5 ${STATUS_PILL[clip.status] ?? "bg-white/10 text-neutral-300"}`}>
            {clip.status}
          </span>
          <span className="text-neutral-400 tabular-nums">
            {formatClock(clip.start_s)}–{formatClock(clip.end_s)} · {clip.length_s.toFixed(1)}s
            {renderedLength !== null && ` · Short ${renderedLength.toFixed(1)}s`}
          </span>
        </div>
        <p className="truncate text-xs text-neutral-500" title={clip.stream_title ?? undefined}>
          {clip.streamer ?? "Unknown streamer"} · {clip.stream_title ?? "Unknown stream"}
        </p>

        <label className="flex flex-col gap-1 text-xs text-neutral-400">
          Title
          <input className={FIELD_CLASS} value={title} maxLength={100} onChange={(e) => setTitle(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-neutral-400">
          Hook (burned into the video)
          <input className={FIELD_CLASS} value={hook} onChange={(e) => setHook(e.target.value)} />
        </label>
        <label className="flex flex-col gap-1 text-xs text-neutral-400">
          Description
          <textarea
            className={`${FIELD_CLASS} min-h-16 resize-y`}
            value={description}
            maxLength={5000}
            onChange={(e) => setDescription(e.target.value)}
          />
        </label>
        {dirty && (
          <div className="flex gap-2">
            <button
              type="button"
              disabled={locked}
              onClick={save}
              className="rounded-md bg-sky-500 px-3 py-1 text-xs font-medium text-black disabled:opacity-40"
            >
              Save
            </button>
            <button
              type="button"
              onClick={() => {
                setTitle(clip.title ?? "");
                setHook(clip.hook ?? "");
                setDescription(clip.description ?? "");
              }}
              className="rounded-md bg-white/10 px-3 py-1 text-xs"
            >
              Undo
            </button>
          </div>
        )}

        {clip.transcript && (
          <details className="text-xs text-neutral-400">
            <summary className="cursor-pointer select-none">Transcript</summary>
            <p className="mt-1 whitespace-pre-wrap text-neutral-300">{clip.transcript}</p>
          </details>
        )}

        <div className="grid grid-cols-2 gap-2 pt-1">
          <button
            type="button"
            disabled={locked}
            onClick={() => actions.approve(clip)}
            className="rounded-md bg-emerald-500 py-1.5 font-medium text-black disabled:opacity-40"
          >
            Approve <kbd className="text-xs opacity-60">A</kbd>
          </button>
          <button
            type="button"
            disabled={locked}
            onClick={() => actions.reject(clip)}
            className="rounded-md bg-rose-500 py-1.5 font-medium text-white disabled:opacity-40"
          >
            Reject <kbd className="text-xs opacity-60">R</kbd>
          </button>
        </div>
        <div className="grid grid-cols-4 gap-1">
          {trimButtons.map(([label, startDelta, endDelta]) => (
            <button
              key={label}
              type="button"
              disabled={locked}
              onClick={() => actions.retrim(clip, startDelta, endDelta)}
              className="rounded-md bg-white/10 py-1 text-[11px] hover:bg-white/15 disabled:opacity-40"
            >
              {label}
            </button>
          ))}
        </div>
        {(error || clip.render_error) && (
          <p className="text-xs text-rose-400">{error ?? `Re-render failed: ${clip.render_error}`}</p>
        )}
      </div>
    </article>
  );
}
