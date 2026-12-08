import type { Metadata } from "next";
import MySites from "@/components/sites/MySites";

export const metadata: Metadata = { title: "Your sites" };

export default function SitesPage() {
  return <MySites />;
}
