"use client";

/**
 * Appearance preference: theme (system / light / dark). Stored in localStorage; applied as a class on
 * <html> (an inline script in layout.tsx applies it before the first paint, so there is no flash).
 * Reduced transparency follows the operating system (prefers-reduced-transparency, see globals.css).
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState, useSyncExternalStore } from "react";

export type ThemeChoice = "system" | "light" | "dark";

interface Prefs {
  theme: ThemeChoice;
  setTheme: (t: ThemeChoice) => void;
  dark: boolean;
  reducedMotion: boolean;
}

const PrefsContext = createContext<Prefs | null>(null);

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* private mode: preference only lasts for this page */
  }
}

function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (cb) => {
      const m = window.matchMedia(query);
      m.addEventListener("change", cb);
      return () => m.removeEventListener("change", cb);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
}

export function PrefsProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeChoice>("system");
  const systemDark = useMedia("(prefers-color-scheme: dark)");
  const reducedMotion = useMedia("(prefers-reduced-motion: reduce)");

  useEffect(() => {
    const t = read("evgap-theme");
    // eslint-disable-next-line react-hooks/set-state-in-effect -- sync from localStorage after hydration
    if (t === "light" || t === "dark" || t === "system") setThemeState(t);
  }, []);

  const dark = theme === "dark" || (theme === "system" && systemDark);

  useEffect(() => {
    const el = document.documentElement;
    el.classList.toggle("dark", dark);
  }, [dark]);

  const setTheme = useCallback((t: ThemeChoice) => {
    setThemeState(t);
    write("evgap-theme", t);
  }, []);

  const value = useMemo(
    () => ({ theme, setTheme, dark, reducedMotion }),
    [theme, setTheme, dark, reducedMotion],
  );
  return <PrefsContext.Provider value={value}>{children}</PrefsContext.Provider>;
}

export function usePrefs(): Prefs {
  const p = useContext(PrefsContext);
  if (!p) throw new Error("usePrefs outside PrefsProvider");
  return p;
}

/** Runs before React: applies the stored theme to avoid a flash of the wrong theme. */
export const PREFS_BOOT_SCRIPT = `(function(){try{var t=localStorage.getItem('evgap-theme')||'system';var d=t==='dark'||(t==='system'&&matchMedia('(prefers-color-scheme: dark)').matches);if(d)document.documentElement.classList.add('dark');}catch(e){}})();`;
