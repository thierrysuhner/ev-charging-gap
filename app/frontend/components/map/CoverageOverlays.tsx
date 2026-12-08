"use client";

/** Coverage view for municipalities: KPI bar, tooltip, detail panel and the plan (docs/methodology.md). */
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Loader2, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { GlassButton } from "@/components/liquid-glass";
import {
  getCellCoverage,
  type CellCoverage,
  type CoverageBody,
  type CoverageEvaluation,
  type CoveragePlan,
  type CoverageStage,
  type Geometry,
} from "@/lib/api";
import { STAGE_CSS } from "@/lib/colors";
import { fmtChf, fmtChfCompact, fmtInt, fmtPct } from "@/lib/format";
import { S } from "@/lib/strings";
import { Slider } from "../Slider";

const spring = { type: "spring" as const, stiffness: 380, damping: 32, mass: 0.9 };
const STAGES: CoverageStage[] = ["self", "contribution", "support"];
const C = S.coverage;

/** Funding stage as a small chip (colour + text, never colour alone). */
export function StageChip({ stage }: { stage: CoverageStage | number | null | undefined }) {
  const key = typeof stage === "number" ? (stage >= 0 ? STAGES[stage] : null) : stage;
  if (!key) return <span className="text-fg-2">{S.format.na}</span>;
  const k = STAGES.indexOf(key);
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: STAGE_CSS[k] }} aria-hidden />
      {C.stagesShort[key]}
    </span>
  );
}

// ------------------------------------------------------------------ KPIs
export function CoverageKpiBar({ cv, updating }: { cv: CoverageEvaluation | null; updating: boolean }) {
  const k = cv?.kpis;
  const items = [
    {
      label: C.kpi.unserved,
      value: k ? fmtInt(k.unserved) : "…",
      sub: k ? C.kpi.unservedSub(fmtInt(k.unserved_upper)) : "",
    },
    {
      label: C.kpi.sites,
      value: k ? fmtInt(k.sites_worth) : "…",
      sub: k ? C.kpi.sitesSub(fmtInt(k.stages.self), fmtInt(k.stages.contribution)) : "",
    },
    {
      label: C.kpi.contribution,
      value: k ? fmtChfCompact(k.contribution_needed) : "…",
      sub: k ? C.kpi.contributionSub(fmtInt(k.stages.contribution)) : "",
    },
  ];
  return (
    <div className="glass-regular flex items-stretch gap-1 rounded-[24px] px-2 py-2" aria-live="polite">
      {items.map((it, i) => (
        <div key={it.label} className={`min-w-[110px] max-w-[170px] px-3 py-1 ${i > 0 ? "border-l border-[var(--hairline)]" : ""}`}>
          <div className="whitespace-nowrap text-[12px] font-medium text-fg-2">{it.label}</div>
          <div className="tabular whitespace-nowrap text-[26px] font-light leading-tight tracking-tight text-fg">{it.value}</div>
          <div className="tabular text-[11px] leading-snug text-fg-2">{it.sub}</div>
        </div>
      ))}
      <div className="grid w-6 place-items-center" aria-hidden={!updating}>
        {updating && <Loader2 size={16} className="animate-spin text-fg-2" aria-label={S.controls.updating} />}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ tooltip (opaque)
export function CoverageTooltip({
  hover,
  geo,
  cv,
}: {
  hover: { index: number; x: number; y: number } | null;
  geo: Geometry | null;
  cv: CoverageEvaluation | null;
}) {
  if (!hover || !geo) return null;
  const i = hover.index;
  const worth = (cv?.newly_served[i] ?? 0) >= (cv?.min_unserved ?? 10);
  const rows: [string, React.ReactNode][] = [
    [S.tooltip.residents, fmtInt(geo.props.pop[i])],
    [C.tooltip.unserved, fmtInt(cv?.unserved[i])],
    [C.tooltip.upper, fmtInt(cv?.unserved_upper[i])],
    [C.tooltip.newly, fmtInt(cv?.newly_served[i])],
    [C.tooltip.stage, worth ? <StageChip stage={cv?.stage[i]} /> : C.noSite],
    [C.tooltip.gap, worth ? fmtChf(cv?.funding_gap_chf[i]) : S.format.na],
    [C.tooltip.npv, fmtChf(cv?.npv_chf[i])],
  ];
  const left = Math.min(hover.x + 16, (typeof window !== "undefined" ? window.innerWidth : 1200) - 260);
  return (
    <div
      className="pointer-events-none absolute z-40 w-60 rounded-2xl border border-[var(--hairline)] bg-[var(--tooltip-bg)] p-3 text-[12px] text-fg shadow-xl"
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

// ------------------------------------------------------------------ detail panel: the three ways side by side
export function CoverageDetailPanel({
  index,
  geo,
  body,
  selectedSolution,
  minUnserved,
  siteHref,
  onClose,
}: {
  index: number | null;
  geo: Geometry | null;
  /** current settings (debounced) without the solution: the panel shows all three */
  body: Omit<CoverageBody, "solution"> | null;
  selectedSolution: string;
  /** a site must newly serve at least this many cars to get a stage */
  minUnserved: number;
  siteHref: (id: string, charger: string) => string;
  onClose: () => void;
}) {
  const id = index !== null && geo ? geo.cell_id[index] : null;
  const [loaded, setLoaded] = useState<{ key: string; data: CellCoverage | null } | null>(null);
  const key = id && body ? `${id}|${JSON.stringify(body)}` : null;
  useEffect(() => {
    if (!id || !body || !key) return;
    let alive = true;
    getCellCoverage(id, body)
      .then((d) => alive && setLoaded({ key, data: d }))
      .catch(() => alive && setLoaded({ key, data: null }));
    return () => {
      alive = false;
    };
  }, [id, body, key]);
  const data = loaded?.key === key ? loaded.data : null;
  const loading = key !== null && loaded?.key !== key;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <AnimatePresence>
      {index !== null && geo && id && (
        <motion.aside
          key="coverage-panel"
          initial={{ opacity: 0, x: 40, scale: 0.97 }}
          animate={{ opacity: 1, x: 0, scale: 1 }}
          exit={{ opacity: 0, x: 40, scale: 0.97 }}
          transition={spring}
          className="glass-regular pointer-events-auto flex max-h-full w-[340px] flex-col overflow-hidden rounded-[24px]"
          aria-label={`${geo.props.gemeinde[index]} (${geo.props.kanton[index]})`}
        >
          <div className="flex items-start justify-between gap-3 p-5 pb-3">
            <h2 className="text-xl font-semibold leading-tight tracking-tight">
              {geo.props.gemeinde[index]} <span className="font-normal text-fg-2">{geo.props.kanton[index]}</span>
            </h2>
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
          <div className="overflow-y-auto px-5 pb-5" aria-busy={loading}>
            <dl className="grid grid-cols-2 gap-3">
              {[
                [C.panel.unserved, fmtInt(data?.unserved)],
                [C.panel.upper, fmtInt(data?.unserved_upper)],
              ].map(([k, v]) => (
                <div key={k} className="rounded-2xl bg-[var(--hairline)] px-3 py-2">
                  <dt className="text-[11px] font-medium text-fg-2">{k}</dt>
                  <dd className="tabular text-[17px] font-medium">{loading ? "…" : v}</dd>
                </div>
              ))}
            </dl>
            <div className="mb-2 mt-4 text-[12px] font-semibold text-fg-2">{C.panel.compare}</div>
            {loading && !data ? (
              <p className="text-[13px] text-fg-2">{C.panel.loading}</p>
            ) : (
              <ul className="space-y-2">
                {(data?.solutions ?? []).map((s) => (
                  <li
                    key={s.solution}
                    className={`rounded-2xl px-3 py-2.5 ${
                      s.solution === selectedSolution ? "bg-[var(--surface-2)] ring-1 ring-accent-ink" : "bg-[var(--hairline)]"
                    }`}
                  >
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold">{C.solutionsLong[s.solution]}</span>
                      {s.available ? (
                        <span className="text-[12px]">
                          {(s.newly_served ?? 0) >= minUnserved ? <StageChip stage={s.stage} /> : C.noSite}
                        </span>
                      ) : (
                        <span className="text-[12px] text-fg-2">{C.panel.noPrediction}</span>
                      )}
                    </div>
                    {s.available && (
                      <dl className="tabular grid grid-cols-3 gap-x-2 gap-y-1.5">
                        {(
                          [
                            [C.panel.newly, fmtInt(s.newly_served)],
                            [C.panel.chance, fmtPct(s.break_even_chance)],
                            [C.panel.npv, fmtChf(s.npv_chf)],
                            [C.panel.gap, fmtChf(s.funding_gap_chf)],
                            [C.panel.investment, fmtChf(s.capex_chf)],
                            [C.panel.perEv, fmtChf(s.cost_per_ev)],
                          ] as [string, string][]
                        ).map(([k, v]) => (
                          <div key={k}>
                            <dt className="text-[11px] leading-tight text-fg-2">{k}</dt>
                            <dd className="whitespace-nowrap text-[13px] font-medium">{v}</dd>
                          </div>
                        ))}
                      </dl>
                    )}
                  </li>
                ))}
              </ul>
            )}
            <Link
              href={siteHref(id, selectedSolution)}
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

// ------------------------------------------------------------------ plan (a section of the sidebar)
export function CoveragePlanSection({
  n,
  max,
  setN,
  active,
  onRun,
  onClear,
  plan,
  running,
  onPick,
}: {
  n: number;
  max: number;
  setN: (n: number) => void;
  active: boolean;
  onRun: () => void;
  onClear: () => void;
  plan: CoveragePlan | null;
  running: boolean;
  onPick: (cellId: string) => void;
}) {
  const s = plan?.summary;
  return (
    <section className="border-t border-[var(--hairline)] px-5 py-4">
      <h2 className="mb-3 text-[12px] font-semibold uppercase tracking-[0.06em] text-fg-2">{C.plan.heading}</h2>
      <div className="space-y-4">
        <Slider label={C.plan.sites} value={n} min={1} max={max} step={1} onChange={setN} format={(v) => fmtInt(v)} />
        <div className="flex gap-2">
          <GlassButton
            material="tinted"
            onClick={onRun}
            icon={running ? <Loader2 className="animate-spin" aria-hidden /> : undefined}
            iconPosition="start"
            className="flex-1 bg-accent-ink text-on-accent"
          >
            {running ? C.plan.running : C.plan.run(n)}
          </GlassButton>
          {active && (
            <GlassButton material="tinted" onClick={onClear} className="bg-[var(--surface-2)] text-accent-ink">
              {C.plan.clear}
            </GlassButton>
          )}
        </div>
        {active && plan && s && (
          <div aria-live="polite" className="space-y-3">
            {s.planned === 0 ? (
              <p className="text-[13px] text-fg-2">{C.plan.none}</p>
            ) : (
              <>
                <dl className="grid grid-cols-2 gap-2 text-[12px]">
                  <div className="col-span-2 rounded-2xl bg-[var(--hairline)] px-3 py-2">
                    <dt className="text-fg-2">{C.plan.served}</dt>
                    <dd className="tabular text-[17px] font-medium">
                      {fmtPct(s.served_share_before)} → {fmtPct(s.served_share_after)}
                    </dd>
                    <dd className="tabular text-fg-2">{C.plan.newly(fmtInt(s.newly_served))}</dd>
                  </div>
                  <div className="rounded-2xl bg-[var(--hairline)] px-3 py-2">
                    <dt className="text-fg-2">{C.plan.contributions}</dt>
                    <dd className="tabular text-[15px] font-medium">{fmtChf(s.contribution_total)}</dd>
                  </div>
                  <div className="rounded-2xl bg-[var(--hairline)] px-3 py-2">
                    <dt className="text-fg-2">{C.plan.support}</dt>
                    <dd className="tabular text-[15px] font-medium">{fmtChf(s.support_total)}</dd>
                  </div>
                </dl>
                <ol className="space-y-1">
                  {plan.picks.map((p) => (
                    <li key={p.cell_id}>
                      <button
                        type="button"
                        onClick={() => onPick(p.cell_id)}
                        className="w-full rounded-xl px-2 py-1.5 text-left text-[12px] hover:bg-[var(--hairline)]"
                      >
                        <span className="flex items-baseline justify-between gap-2">
                          <span className="truncate font-medium">
                            <span className="tabular mr-1.5 text-fg-2">{p.order}</span>
                            {p.gemeinde} <span className="text-fg-2">{p.kanton}</span>
                          </span>
                          <StageChip stage={p.stage} />
                        </span>
                        <span className="tabular flex justify-between gap-2 text-fg-2">
                          <span>
                            {fmtInt(p.newly_served)} {C.plan.cars}
                            {p.competes_with > 0 ? `, ${C.plan.competes(p.competes_with)}` : ""}
                          </span>
                          <span>
                            {p.stage === "self"
                              ? `${C.tooltip.npv} ${fmtChf(p.npv_chf)}`
                              : `${C.tooltip.gap} ${fmtChf(p.funding_gap_chf)}`}
                          </span>
                        </span>
                      </button>
                    </li>
                  ))}
                </ol>
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
