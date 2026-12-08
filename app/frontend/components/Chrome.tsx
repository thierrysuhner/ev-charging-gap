"use client";

/** Navigation, appearance switches and the demo-mode banner, shared by all pages. */
import { AlertTriangle, BarChart3, BookOpen, Map as MapIcon, MapPin, Monitor, Moon, Sun, Zap } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState, type MouseEvent } from "react";
import { GlassButton, GlassLens, GlassTabs } from "@/components/liquid-glass";
import { usePathname, useRouter } from "next/navigation";
import type { Meta } from "@/lib/api";
import { usePrefs, type ThemeChoice } from "@/lib/prefs";
import { S } from "@/lib/strings";

export function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <Link href="/" className="flex items-center gap-2.5 rounded-full">
      <span className="grid h-9 w-9 place-items-center rounded-full bg-accent text-on-accent shadow-[0_2px_10px_rgba(11,143,124,0.35)]">
        <Zap size={18} strokeWidth={2.25} aria-hidden />
      </span>
      <span className="leading-tight">
        <span className="block text-[15px] font-semibold tracking-tight text-fg">{S.app.name}</span>
        {!compact && <span className="block text-xs text-fg-2">{S.app.tagline}</span>}
      </span>
    </Link>
  );
}

/** The working pages; Method & data sits next to the appearance switch (MethodLink), so these fit on one line. */
const LINKS = [
  { href: "/", label: S.nav.map, icon: MapIcon },
  { href: "/ranking/", label: S.nav.ranking, icon: BarChart3 },
  { href: "/sites/", label: S.nav.sites, icon: MapPin },
];

/** How long the lens takes to slide to the page just chosen before that page opens (ms). */
const SLIDE_MS = 280;

/** The selected page's pill, as in the segmented controls inside panels (SegmentedControl, variant "inset"). */
const HIGHLIGHT = "bg-[var(--surface)] ring-1 ring-accent/60";

const norm = (p: string) => (p.endsWith("/") ? p : `${p}/`);

/**
 * Page switcher: real links (aria-current on the open page) with the sliding glass lens of Liquid Glass UI
 * (GlassLens; the links are marked data-glass-option). A click lets the lens slide to the chosen page first and
 * opens it once the lens has arrived; with reduced motion, or a click that opens a new tab, the link works as usual.
 */
function PageSwitch({ label, links }: { label: string; links: { href: string; label: string; icon: typeof MapIcon }[] }) {
  const path = usePathname();
  const router = useRouter();
  const current = links.find((l) => norm(l.href) === norm(path))?.href ?? null;
  const [picked, setPicked] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const value = picked ?? current;

  const go = (e: MouseEvent<HTMLAnchorElement>, href: string) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (href === current) {
      e.preventDefault();
      return;
    }
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    e.preventDefault();
    setPicked(href);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => router.push(href), SLIDE_MS);
  };

  return (
    <nav aria-label={label} className="flex shrink-0">
      <div data-glass-host="" className="relative isolate inline-flex items-center gap-0.5 rounded-full bg-black/[0.05] p-0.5 dark:bg-white/[0.08]">
        <GlassLens value={value} />
        {links.map(({ href, label: text, icon: Icon }) => {
          const selected = href === value;
          return (
            <Link
              key={href}
              href={href}
              data-glass-option=""
              draggable={false}
              aria-current={href === current ? "page" : undefined}
              title={text}
              onClick={(e) => go(e, href)}
              className={`relative inline-flex h-7 min-w-7 items-center justify-center gap-1.5 rounded-full px-3 text-[13px] font-semibold whitespace-nowrap outline-none transition-colors duration-200 select-none focus-visible:ring-2 focus-visible:ring-[var(--glass-focus)] [[data-glass-moving]_&]:transition-none [&_svg]:size-3.5 [&_svg]:shrink-0 ${
                selected ? "text-fg [[data-glass-traveling]_&]:text-fg-2" : "text-fg-2 hover:text-fg"
              }`}
            >
              {selected && (
                <span aria-hidden data-glass-highlight="" className={`absolute inset-0 rounded-full [[data-glass-moving]_&]:opacity-0 ${HIGHLIGHT}`} />
              )}
              <span className="relative z-20 flex">
                <Icon strokeWidth={2} aria-hidden />
              </span>
              {/* small screens: icon only (the label stays for screen readers) */}
              <span className="relative z-20 max-sm:sr-only">{text}</span>
            </Link>
          );
        })}
      </div>
    </nav>
  );
}

export function NavLinks() {
  return <PageSwitch label={S.nav.main} links={LINKS} />;
}

/** Method & data: background reading rather than a working page, so it sits next to the appearance switch
 *  (in a navigation landmark of its own, so screen readers still list it with the pages). */
export function MethodLink() {
  return <PageSwitch label={S.nav.more} links={[{ href: "/method/", label: S.nav.method, icon: BookOpen }]} />;
}

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun }[] = [
  { value: "system", label: S.theme.system, icon: Monitor },
  { value: "light", label: S.theme.light, icon: Sun },
  { value: "dark", label: S.theme.dark, icon: Moon },
];

export function AppearanceControls() {
  const { theme, setTheme } = usePrefs();
  return (
    <GlassTabs
      aria-label={S.theme.label}
      size="sm"
      value={theme}
      onValueChange={setTheme}
      highlightClassName={HIGHLIGHT}
      options={THEMES.map(({ value, label, icon: Icon }) => ({
        value,
        label: "",
        "aria-label": label,
        icon: (
          <span title={label} className={theme === value ? "text-fg" : "text-fg-2"}>
            <Icon aria-hidden />
          </span>
        ),
      }))}
    />
  );
}

/** Clearly visible as long as test data or the placeholder business case are active. */
export function DemoBanner({ meta, className = "" }: { meta: Meta | null; className?: string }) {
  if (!meta) return null;
  const parts: string[] = [];
  if (meta.is_mock) parts.push(S.banner.mockData);
  if (meta.business.kind === "stub") parts.push(S.banner.stub);
  if (!parts.length) return null;
  return (
    <div
      role="status"
      className={`flex items-center gap-2.5 rounded-full bg-warn px-4 py-2 text-[13px] font-medium text-[#0e1726] shadow-[0_6px_20px_-6px_rgba(255,176,32,0.6)] ${className}`}
    >
      <AlertTriangle size={16} strokeWidth={2.25} aria-hidden className="shrink-0" />
      <span>
        <strong className="font-semibold">{S.banner.title}:</strong> {S.banner.text(parts)}{" "}
        <Link href="/method/#status" className="font-semibold underline underline-offset-2">
          {S.banner.more}
        </Link>
      </span>
    </div>
  );
}

/** Header for the content pages (ranking, site, method): a glass bar over a calm page. */
export function PageHeader({ meta }: { meta: Meta | null }) {
  return (
    <header className="sticky top-0 z-30 px-4 pt-3 sm:px-6">
      <div className="glass-regular mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 rounded-[24px] px-4 py-2.5">
        <div className="flex items-center gap-4">
          <Brand compact />
          <NavLinks />
        </div>
        <div className="flex items-center gap-2">
          <MethodLink />
          <AppearanceControls />
        </div>
      </div>
      <div className="mx-auto mt-2 flex max-w-7xl justify-center">
        <DemoBanner meta={meta} />
      </div>
    </header>
  );
}

export function ApiError({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div role="alert" className="surface mx-auto mt-10 max-w-lg p-6 text-sm">
      <p className="mb-1 font-semibold text-fg">{S.app.apiError}</p>
      <p className="mb-4 text-fg-2">{message}</p>
      <GlassButton material="tinted" onClick={onRetry} className="bg-accent-ink text-on-accent">
        {S.app.retry}
      </GlassButton>
    </div>
  );
}
