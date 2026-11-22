"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { api, CLIP_STATUSES, STATS_CHANGED_EVENT, type StatusCounts } from "@/lib/api";

const NAV_LINKS = [
  { href: "/", label: "Review" },
  { href: "/schedule", label: "Schedule" },
];

const STATUS_STYLES: Partial<Record<keyof StatusCounts, string>> = {
  rendered: "text-sky-300",
  approved: "text-emerald-300",
  rejected: "text-rose-300",
  scheduled: "text-amber-300",
  published: "text-violet-300",
};

export default function Header() {
  const pathname = usePathname();
  const [counts, setCounts] = useState<StatusCounts | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    const load = () =>
      api
        .stats()
        .then((stats) => {
          setCounts(stats);
          setOffline(false);
        })
        .catch(() => setOffline(true));
    load();
    window.addEventListener(STATS_CHANGED_EVENT, load);
    return () => window.removeEventListener(STATS_CHANGED_EVENT, load);
  }, []);

  return (
    <header className="sticky top-0 z-20 border-b border-white/10 bg-[#0b0b0f]/90 backdrop-blur">
      <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center gap-x-6 gap-y-2">
        <span className="font-semibold tracking-tight">Clipper</span>
        <nav className="flex gap-1">
          {NAV_LINKS.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className={`px-3 py-1 rounded-md text-sm ${
                pathname === link.href ? "bg-white/10 text-white" : "text-neutral-400 hover:text-white"
              }`}
            >
              {link.label}
            </Link>
          ))}
        </nav>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-neutral-400 ml-auto">
          {offline && <span className="text-rose-400">API offline</span>}
          {counts &&
            CLIP_STATUSES.map((status) => (
              <span key={status}>
                {status.replace("_", " ")}{" "}
                <span className={`font-mono tabular-nums ${STATUS_STYLES[status] ?? "text-neutral-200"}`}>
                  {counts[status]}
                </span>
              </span>
            ))}
        </div>
      </div>
    </header>
  );
}
