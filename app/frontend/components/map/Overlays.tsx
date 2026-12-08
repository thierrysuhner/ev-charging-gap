"use client";

/** Functional layer over the map: KPI bar, legend, zoom controls, tooltip, detail panel. */
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Loader2, Maximize2, Minus, Plus, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { GlassButton, GlassButtonGroup, GlassButtonGroupItem, GlassButtonGroupSeparator } from "@/components/liquid-glass";
import { getCell, type CellDetail, type ChargerKey, type Evaluation, type Geometry } from "@/lib/api";
import type { Legend } from "@/lib/cellColors";
import { cssGradient, STAGE_CSS } from "@/lib/colors";
import { fmtChf, fmtChfCompact, fmtInt, fmtKm, fmtPct } from "@/lib/format";
import { usePrefs } from "@/lib/prefs";
import { S } from "@/lib/strings";

const spring = { type: "spring" as const, stiffness: 380, damping: 32, mass: 0.9 };

// ------------------------------------------------------------------ KPIs
export function KpiBar({ ev, updating }: { ev: Evaluation | null; updating: boolean }) {
  const k = ev?.kpis;
  const items = [
    { label: S.kpi.gapCells, value: k ? fmtInt(k.gap_cells) : "…", sub: k ? S.kpi.ofVisible(fmtInt(k.visible_cells)) : "" },
    { label: S.kpi.top50, value: k ? fmtChfCompact(k.top50_npv_chf) : "…", sub: k ? `${k.top_n} cells` : "" },
    { label: S.kpi.popShare, value: k ? fmtPct(k.pop_share_gap, 1) : "…", sub: k ? `${fmtInt(k.pop_in_gap)} people` : "" },
  ];
  return (
    <div className="glass-regular flex items-stretch gap-1 rounded-[24px] px-2 py-2" aria-live="polite">
      {items.map((it, i) => (
        <div key={it.label} className={`min-w-[120px] px-4 py-1 ${i > 0 ? "border-l border-[var(--hairline)]" : ""}`}>
          <div className="text-[12px] font-medium text-fg-2">{it.label}</div>
          <div className="tabular text-[26px] font-light leading-tight tracking-tight text-fg">{it.value}</div>
          <div className="tabular text-[11px] text-fg-2">{it.sub}</div>
        </div>
      ))}
      <div className="grid w-6 place-items-center" aria-hidden={!updating}>
        {updating && <Loader2 size={16} className="animate-spin text-fg-2" aria-label={S.controls.updating} />}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ legend (clear glass chips)
export function LegendChips({
  legend,
  title,
  planned = false,
}: {
  legend: Legend | null;
  /** long name of the metric, for screen readers */
  title: string;
  /** a coverage plan is shown (outlined cells) */
  planned?: boolean;
}) {
  const { dark } = usePrefs();
  if (!legend) return null;
  return (
    <div className="glass-clear flex items-center gap-3 rounded-full px-4 py-2 text-[12px]" aria-label={S.legend.title}>
      {planned && (
        <span className="flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px] ring-2 ring-fg" aria-hidden />
          {S.legend.planned}
        </span>
      )}
      {legend.kind === "stages" ? (
        (["self", "contribution", "support"] as const).map((k, i) => (
          <span key={k} className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-[3px]" style={{ background: STAGE_CSS[i] }} aria-hidden />
            {S.coverage.stagesShort[k]}
          </span>
        ))
      ) : legend.kind === "gap" ? (
        <>
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-[3px] bg-gap ring-1 ring-white" aria-hidden />
            {S.legend.gap}
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-[3px] bg-[#9aa6b8]/70" aria-hidden />
            {S.legend.noGap}
          </span>
        </>
      ) : (
        <>
          <span className="sr-only">{title}</span>
          <span className="tabular">{legend.min}</span>
          <span
            className="h-2.5 w-28 rounded-full ring-1 ring-white/40"
            style={{ background: cssGradient(legend.scale, dark) }}
            aria-hidden
          />
          <span className="tabular">{legend.max}</span>
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ zoom (Liquid Glass button group)
/** One body of glass for the map actions; tinted, because the glass cannot see the WebGL map behind it. */
export function ZoomControls({ onZoom, onReset }: { onZoom: (d: number) => void; onReset: () => void }) {
  return (
    <GlassButtonGroup
      aria-label={S.zoom.label}
      orientation="vertical"
      material="tinted"
      className="bg-[var(--tooltip-bg)] text-fg"
    >
      <GlassButtonGroupItem onClick={() => onZoom(1)} aria-label={S.zoom.in} title={S.zoom.in}>
        <Plus strokeWidth={2.25} aria-hidden />
      </GlassButtonGroupItem>
      <GlassButtonGroupItem onClick={() => onZoom(-1)} aria-label={S.zoom.out} title={S.zoom.out}>
        <Minus strokeWidth={2.25} aria-hidden />
      </GlassButtonGroupItem>
      <GlassButtonGroupSeparator />
      <GlassButtonGroupItem onClick={onReset} aria-label={S.zoom.reset} title={S.zoom.reset}>
        <Maximize2 strokeWidth={2.25} aria-hidden />
      </GlassButtonGroupItem>
    </GlassButtonGroup>
  );
}

// ------------------------------------------------------------------ tooltip (opaque: never glass on glass)
export function CellTooltip({
  hover,
  geo,
  ev,
}: {
  hover: { index: number; x: number; y: number } | null;
  geo: Geometry | null;
  ev: Evaluation | null;
}) {
  if (!hover || !geo) return null;
  const i = hover.index;
  const rows: [string, string][] = [
    [S.tooltip.residents, fmtInt(geo.props.pop[i])],
    [S.tooltip.points3x3, fmtInt(geo.props.cp_total_3x3[i])],
    [S.tooltip.occupancy, fmtPct(ev?.pred_occupancy[i], 1)],
    [S.tooltip.chance, fmtPct(ev?.break_even_chance[i])],
    [S.tooltip.npv, fmtChf(ev?.npv_chf[i])],
    [S.tooltip.gap, ev?.gap[i] ? S.tooltip.yes : S.tooltip.no],
  ];
  const left = Math.min(hover.x + 16, (typeof window !== "undefined" ? window.innerWidth : 1200) - 240);
  return (
    <div
      className="pointer-events-none absolute z-40 w-56 rounded-2xl border border-[var(--hairline)] bg-[var(--tooltip-bg)] p-3 text-[12px] text-fg shadow-xl"
      style={{ left, top: hover.y + 16 }}
      role="tooltip"
    >
      <div className="mb-1.5 font-semibold">
        {geo.props.gemeinde[i]} <span className="font-normal text-fg-2">({geo.props.kanton[i]})</span>
      </div>
      <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-0.5">
        {rows.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-fg-2">{k}</dt>
            <dd className="tabular text-right font-medium">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

// ------------------------------------------------------------------ detail panel (regular glass)
export function DetailPanel({
  index,
  geo,
  ev,
  charger,
  siteHref,
  onClose,
}: {
  index: number | null;
  geo: Geometry | null;
  ev: Evaluation | null;
  charger: ChargerKey;
  siteHref: (id: string) => string;
  onClose: () => void;
}) {
  const id = index !== null && geo ? geo.cell_id[index] : null;
  const [detail, setDetail] = useState<CellDetail | null>(null);
  useEffect(() => {
    if (!id) return;
    let alive = true;
    getCell(id)
      .then((d) => alive && setDetail(d))
      .catch(() => alive && setDetail(null));
    return () => {
      alive = false;
    };
  }, [id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <AnimatePresence>
      {index !== null && geo && id && (
        <motion.aside
          key="panel"
          initial={{ opacity: 0, x: 40, scale: 0.97 }}
          animate={{ opacity: 1, x: 0, scale: 1 }}
          exit={{ opacity: 0, x: 40, scale: 0.97 }}
          transition={spring}
          className="glass-regular pointer-events-auto flex max-h-full w-[340px] flex-col overflow-hidden rounded-[24px]"
          aria-label={`${geo.props.gemeinde[index]} (${geo.props.kanton[index]})`}
        >
          <div className="flex items-start justify-between gap-3 p-5 pb-3">
            <div>
              <h2 className="text-xl font-semibold leading-tight tracking-tight">
                {geo.props.gemeinde[index]} <span className="font-normal text-fg-2">{geo.props.kanton[index]}</span>
              </h2>
            </div>
            <GlassButton
              size="sm"
              material="tinted"
              onClick={onClose}
              aria-label={S.panel.close}
              className="w-8 !px-0 bg-[var(--surface-2)] text-fg"
            >
              <X aria-hidden />
            </GlassButton>
          </div>
          <div className="overflow-y-auto px-5 pb-5">
            {ev?.gap[index] && (
              <div className="mb-3 inline-flex items-center gap-1.5 rounded-full bg-gap px-3 py-1 text-xs font-semibold text-[#0e1726]">
                {S.legend.gap}
              </div>
            )}
            <dl className="grid grid-cols-2 gap-3">
              {[
                [S.tooltip.residents, fmtInt(geo.props.pop[index])],
                [`${S.tooltip.occupancy}, ${S.chargersShort[charger]}`, fmtPct(ev?.pred_occupancy[index], 1)],
                [S.results.break_even_occupancy, fmtPct(ev?.break_even_occupancy[index], 1)],
                [S.tooltip.chance, fmtPct(ev?.break_even_chance[index])],
                [S.tooltip.npv, fmtChf(ev?.npv_chf[index])],
                [S.tooltip.nearest, fmtKm(ev?.nearest_same_kind_km[index])],
              ].map(([k, v]) => (
                <div key={k} className="rounded-2xl bg-[var(--hairline)] px-3 py-2">
                  <dt className="text-[11px] font-medium text-fg-2">{k}</dt>
                  <dd className="tabular text-[17px] font-medium">{v}</dd>
                </div>
              ))}
            </dl>
            {detail && (
              <div className="mt-4">
                <div className="mb-2 text-[12px] font-semibold text-fg-2">{S.site.occupancy}</div>
                <ul className="space-y-1.5">
                  {detail.predictions.map((p) => (
                    <li key={p.charger} className="flex items-center gap-2 text-[12px]">
                      <span className="w-14 shrink-0 font-medium">{S.chargersShort[p.charger]}</span>
                      <span className="relative h-2 flex-1 rounded-full bg-[var(--hairline)]">
                        <span
                          className="absolute top-0 h-2 rounded-full bg-accent/35"
                          style={{
                            left: `${Math.min(100, (p.pred_low ?? 0) * 200)}%`,
                            width: `${Math.max(1, Math.min(100, ((p.pred_high ?? 0) - (p.pred_low ?? 0)) * 200))}%`,
                          }}
                        />
                        <span
                          className="absolute top-1/2 h-3 w-1 -translate-y-1/2 rounded-full bg-accent"
                          style={{ left: `${Math.min(100, (p.pred_occupancy ?? 0) * 200)}%` }}
                        />
                      </span>
                      <span className="tabular w-12 text-right">{fmtPct(p.pred_occupancy, 1)}</span>
                    </li>
                  ))}
                </ul>
                <p className="mt-1 text-[11px] text-fg-2">0–50 %</p>
              </div>
            )}
            <Link
              href={siteHref(id)}
              className="mt-5 flex h-11 items-center justify-center gap-2 rounded-full bg-accent-ink font-semibold text-on-accent shadow-[0_4px_16px_-4px_rgba(11,143,124,0.6)] hover:brightness-110"
            >
              {S.panel.open}
              <ArrowRight size={16} aria-hidden />
            </Link>
          </div>
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
