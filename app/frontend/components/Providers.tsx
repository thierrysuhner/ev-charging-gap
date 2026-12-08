"use client";

import { MotionConfig } from "framer-motion";
import { PrefsProvider } from "@/lib/prefs";

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <PrefsProvider>
      {/* "user": springs become instant when the OS asks for reduced motion */}
      <MotionConfig reducedMotion="user">{children}</MotionConfig>
    </PrefsProvider>
  );
}
