"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import ClipCard, { type ClipActions } from "@/components/ClipCard";
import { announceStatsChanged, api, type Clip } from "@/lib/api";

const RENDER_POLL_MS = 3000;

function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export default function ReviewBoard() {
  const [clips, setClips] = useState<Clip[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selected, setSelected] = useState(0);
  const [busy, setBusy] = useState<Set<number>>(new Set());
  const [errors, setErrors] = useState<Record<number, string>>({});

  useEffect(() => {
    api
      .listClips("rendered")
      .then(setClips)
      .catch((error) => setLoadError(messageOf(error)));
  }, []);

  const replaceClip = useCallback((updated: Clip) => {
    setClips((current) => current?.map((clip) => (clip.id === updated.id ? updated : clip)) ?? current);
  }, []);

  const run = useCallback(
    async (clip: Clip, action: () => Promise<Clip>): Promise<boolean> => {
      setBusy((current) => new Set(current).add(clip.id));
      setErrors((current) => {
        const next = { ...current };
        delete next[clip.id];
        return next;
      });
      try {
        replaceClip(await action());
        announceStatsChanged();
        return true;
      } catch (error) {
        setErrors((current) => ({ ...current, [clip.id]: messageOf(error) }));
        return false;
      } finally {
        setBusy((current) => {
          const next = new Set(current);
          next.delete(clip.id);
          return next;
        });
      }
    },
    [replaceClip],
  );

  const actions: ClipActions = useMemo(
    () => ({
      approve: (clip) => void run(clip, () => api.approve(clip.id)),
      reject: (clip) => void run(clip, () => api.reject(clip.id)),
      edit: (clip, edit) => run(clip, () => api.edit(clip.id, edit)),
      retrim: (clip, startDelta, endDelta) => void run(clip, () => api.retrim(clip.id, startDelta, endDelta)),
    }),
    [run],
  );

  const renderingIds = useMemo(
    () => (clips ?? []).filter((clip) => clip.rendering).map((clip) => clip.id),
    [clips],
  );

  useEffect(() => {
    if (renderingIds.length === 0) return;
    const timer = window.setInterval(() => {
      for (const id of renderingIds) {
        api
          .getClip(id)
          .then((clip) => {
            replaceClip(clip);
            if (!clip.rendering) announceStatsChanged();
          })
          .catch(() => undefined);
      }
    }, RENDER_POLL_MS);
    return () => window.clearInterval(timer);
  }, [renderingIds, replaceClip]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!clips || clips.length === 0 || isTyping(event.target) || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      const current = clips[Math.min(selected, clips.length - 1)];
      const key = event.key.toLowerCase();
      if (key === "a" && !current.rendering) actions.approve(current);
      else if (key === "r" && !current.rendering) actions.reject(current);
      else if (key === "arrowright" || key === "arrowdown") setSelected((index) => Math.min(index + 1, clips.length - 1));
      else if (key === "arrowleft" || key === "arrowup") setSelected((index) => Math.max(index - 1, 0));
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [clips, selected, actions]);

  if (loadError) {
    return <p className="text-rose-400">Could not load clips: {loadError}. Is `python -m clipper serve` running?</p>;
  }
  if (!clips) return <p className="text-neutral-400">Loading clips…</p>;
  if (clips.length === 0) return <p className="text-neutral-400">No rendered clips are waiting for review.</p>;

  return (
    <section className="flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h1 className="text-lg font-semibold">Review · {clips.filter((clip) => clip.status === "rendered").length} waiting</h1>
        <p className="text-xs text-neutral-500">
          <kbd>A</kbd> approve · <kbd>R</kbd> reject · arrow keys move between clips
        </p>
      </div>
      <div className="grid gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {clips.map((clip, index) => (
          <ClipCard
            key={clip.id}
            clip={clip}
            selected={index === selected}
            busy={busy.has(clip.id)}
            error={errors[clip.id] ?? null}
            actions={actions}
            onSelect={() => setSelected(index)}
          />
        ))}
      </div>
    </section>
  );
}
