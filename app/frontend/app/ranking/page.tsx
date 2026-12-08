import type { Metadata } from "next";
import RankingTable from "@/components/RankingTable";

export const metadata: Metadata = { title: "Ranking" };

export default function RankingPage() {
  return <RankingTable />;
}
