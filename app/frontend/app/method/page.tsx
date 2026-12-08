import type { Metadata } from "next";
import MethodPage from "@/components/MethodPage";

export const metadata: Metadata = { title: "Method & data" };

export default function Method() {
  return <MethodPage />;
}
