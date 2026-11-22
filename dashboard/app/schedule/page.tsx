import type { Metadata } from "next";
import ScheduleList from "@/components/ScheduleList";

export const metadata: Metadata = { title: "Clipper schedule" };

export default function SchedulePage() {
  return <ScheduleList />;
}
