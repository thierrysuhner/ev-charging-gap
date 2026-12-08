import type { Metadata } from "next";
import { Suspense } from "react";
import SiteDetail from "@/components/site/SiteDetail";
import { S } from "@/lib/strings";

export const metadata: Metadata = { title: "Site detail" };

// /site?cell=<id> instead of a dynamic route, so the static export needs no server.
export default function SitePage() {
  return (
    <Suspense fallback={<p className="p-10 text-center text-fg-2">{S.app.loading}</p>}>
      <SiteDetail />
    </Suspense>
  );
}
