"use client";

/** Controls in one large glass panel (few large glass surfaces instead of many small ones). */
import { ChevronDown, RotateCcw } from "lucide-react";
import { useId, useState } from "react";
import { GlassButton } from "@/components/liquid-glass";
import { GlassSelect } from "@/components/liquid-glass/glass-select";
import type {
  ChargerKey,
  CoverageSolution,
  EnergyPriceMode,
  FastCharger,
  Meta,
  Product,
} from "@/lib/api";
import { fmtInt, fmtParam, fmtPct } from "@/lib/format";
import { shownParams } from "@/lib/params";
import { S } from "@/lib/strings";
import { AppearanceControls, Brand, MethodLink, NavLinks } from "../Chrome";
import { SegmentedControl } from "../SegmentedControl";
import { Slider } from "../Slider";

export interface Controls {
  product: Product;
  /** fast charging: DC 50, 150 or 350 kW */
  charger: ChargerKey;
  /** coverage: AC point in walking distance or a fast-charging hub */
  solution: CoverageSolution;
  radiusM: number;
  /** public contribution as a share of the investment */
  contributionShare: number;
  kanton: string | null;
  minChance: number;
  params: Record<string, number>;
  energyPrices: EnergyPriceMode;
}

const ENERGY_PRICE = "energy_price_chf_kwh";
export const FAST_CHARGERS: FastCharger[] = ["dc_50", "dc_150", "dc_350"];
const HEADING = "text-[12px] font-semibold uppercase tracking-[0.06em] text-fg-2";

/** A group of controls; with `collapsible` the title opens and closes it, and `hint` shows while it is closed. */
function Section({
  title,
  children,
  action,
  collapsible = false,
  defaultOpen = true,
  hint,
}: {
  title: string;
  children: React.ReactNode;
  action?: React.ReactNode;
  collapsible?: boolean;
  defaultOpen?: boolean;
  hint?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const bodyId = useId();
  const shown = !collapsible || open;
  return (
    <section className="border-t border-[var(--hairline)] px-5 py-4">
      <div className={`flex items-center justify-between gap-2 ${shown ? "mb-3" : ""}`}>
        {collapsible ? (
          <h2 className={HEADING}>
            <button
              type="button"
              aria-expanded={open}
              aria-controls={bodyId}
              onClick={() => setOpen(!open)}
              className="-mx-1 flex items-center gap-1 rounded-full px-1 uppercase tracking-[0.06em] hover:text-fg"
            >
              <ChevronDown size={14} aria-hidden className={`transition-transform ${open ? "" : "-rotate-90"}`} />
              {title}
            </button>
          </h2>
        ) : (
          <h2 className={HEADING}>{title}</h2>
        )}
        <div className="flex items-center gap-2">
          {!shown && hint && <span className="text-[12px] text-fg-2">{hint}</span>}
          {action}
        </div>
      </div>
      <div id={bodyId} hidden={!shown} className="space-y-4">
        {children}
      </div>
    </section>
  );
}

/** Value of "all cantons" in the select (the kit's select keeps null for "nothing chosen"). */
const ALL = "all";

function KantonSelect({
  meta,
  value,
  onChange,
}: {
  meta: Meta;
  value: string | null;
  onChange: (v: string | null) => void;
}) {
  return (
    <GlassSelect
      label={S.controls.kanton}
      size="md"
      tempo="quick"
      className="w-full"
      value={value ?? ALL}
      onValueChange={(v) => onChange(v && v !== ALL ? v : null)}
      options={[{ value: ALL, label: S.controls.allKantone }, ...meta.kantone.map((k) => ({ value: k, label: k }))]}
    />
  );
}

export function Sidebar({
  meta,
  controls,
  setControls,
  children,
}: {
  meta: Meta;
  controls: Controls;
  setControls: (c: Controls) => void;
  /** extra sections of the coverage view (the plan) */
  children?: React.ReactNode;
}) {
  const set = <K extends keyof Controls>(k: K, v: Controls[K]) => setControls({ ...controls, [k]: v });
  const setParam = (k: string, v: number) => setControls({ ...controls, params: { ...controls.params, [k]: v } });
  const resetParams = () => setControls({ ...controls, params: { ...meta.defaults }, energyPrices: "municipal" });
  const prices = meta.energy_prices;
  const municipal = prices.available && controls.energyPrices === "municipal";
  const cov = meta.coverage;
  const coverage = controls.product === "coverage" && cov.available;
  const visibleParams = shownParams(meta.params).filter((p) => !(municipal && p.key === ENERGY_PRICE));
  const changed =
    visibleParams.filter((p) => (controls.params[p.key] ?? p.default) !== (meta.defaults[p.key] ?? p.default)).length +
    (prices.available && controls.energyPrices !== "municipal" ? 1 : 0);

  return (
    <div className="glass-regular flex max-h-full w-full flex-col overflow-hidden rounded-[24px]">
      <div className="space-y-3 px-5 pb-4 pt-5">
        <Brand />
        <NavLinks />
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        {cov.available && (
          <Section title={S.product.label}>
            <SegmentedControl
              label={S.product.label}
              size="sm"
              value={controls.product}
              onChange={(v) => set("product", v)}
              options={[
                { value: "fast" as const, label: S.product.fast, title: S.product.fastTitle },
                { value: "coverage" as const, label: S.product.coverage, title: S.product.coverageTitle },
              ]}
            />
          </Section>
        )}

        {coverage ? (
          <>
            <Section title={S.coverage.who}>
              <div>
                <div className="mb-1.5 text-[13px] font-medium">{S.coverage.radius}</div>
                <SegmentedControl
                  label={S.coverage.radius}
                  size="sm"
                  value={String(controls.radiusM)}
                  onChange={(v) => set("radiusM", Number(v))}
                  options={(cov.radii_m ?? []).map((r) => ({ value: String(r), label: `${fmtInt(r)} m` }))}
                />
              </div>
            </Section>

            <Section title={S.coverage.solution}>
              <SegmentedControl
                label={S.coverage.solution}
                size="sm"
                value={controls.solution}
                onChange={(v) => set("solution", v)}
                options={(cov.solutions ?? []).map((s) => ({
                  value: s,
                  label: S.coverage.solutions[s],
                  title: S.coverage.solutionsLong[s],
                }))}
              />
            </Section>

            <Section title={S.coverage.funding}>
              <Slider
                label={S.coverage.contribution}
                value={controls.contributionShare}
                min={0}
                max={cov.max_contribution ?? 0.5}
                step={0.05}
                onChange={(v) => set("contributionShare", v)}
                format={(v) => (v > 0 ? S.coverage.contributionValue(fmtPct(v)) : S.coverage.contributionNone)}
              />
            </Section>

            <Section title={S.controls.filters}>
              <KantonSelect meta={meta} value={controls.kanton} onChange={(v) => set("kanton", v)} />
            </Section>

            {children}
          </>
        ) : (
          <>
            <Section title={S.product.power}>
              <SegmentedControl
                label={S.product.power}
                size="sm"
                value={controls.charger}
                onChange={(v) => set("charger", v)}
                options={FAST_CHARGERS.map((c) => ({ value: c, label: S.chargersShort[c], title: S.chargers[c] }))}
              />
            </Section>

            <Section title={S.controls.filters}>
              <KantonSelect meta={meta} value={controls.kanton} onChange={(v) => set("kanton", v)} />
            </Section>

            <Section title={S.controls.gap}>
              <div>
                <div className="mb-1.5 text-[13px] font-medium">{S.controls.minChance}</div>
                <SegmentedControl
                  label={S.controls.minChance}
                  size="sm"
                  value={String(controls.minChance)}
                  onChange={(v) => set("minChance", Number(v))}
                  options={meta.gap.min_chance_options.map((o) => ({ value: String(o), label: `${Math.round(o * 100)} %` }))}
                />
                {!meta.gap.chance.available && (
                  <p className="mt-2 text-[12px] leading-snug text-fg-2">{S.controls.minChanceFallback}</p>
                )}
              </div>
            </Section>
          </>
        )}

        <Section
          title={S.controls.business}
          collapsible
          defaultOpen={false}
          hint={changed > 0 ? S.controls.changed(changed) : undefined}
          action={
            <GlassButton
              size="sm"
              material="tinted"
              onClick={resetParams}
              icon={<RotateCcw aria-hidden />}
              iconPosition="start"
              className="bg-[var(--surface-2)] text-accent-ink"
            >
              {S.controls.reset}
            </GlassButton>
          }
        >
          {prices.available && (
            <div>
              <div className="mb-1.5 text-[13px] font-medium">{S.controls.energyPrices}</div>
              <SegmentedControl
                label={S.controls.energyPrices}
                size="sm"
                value={controls.energyPrices}
                onChange={(v) => set("energyPrices", v)}
                options={[
                  { value: "municipal" as const, label: S.controls.energyMunicipal },
                  { value: "uniform" as const, label: S.controls.energyUniform },
                ]}
              />
            </div>
          )}
          {visibleParams.map((p) => (
            <Slider
              key={p.key}
              label={S.params[p.key] ?? p.key}
              value={controls.params[p.key] ?? p.default}
              min={p.min}
              max={p.max}
              step={p.step}
              onChange={(v) => setParam(p.key, v)}
              format={(v) => fmtParam(p.unit, v)}
            />
          ))}
        </Section>

        <section className="border-t border-[var(--hairline)] px-5 py-4">
          <h2 className="mb-3 text-[12px] font-semibold uppercase tracking-[0.06em] text-fg-2">{S.theme.label}</h2>
          <div className="flex flex-wrap items-center gap-2">
            <AppearanceControls />
            <MethodLink />
          </div>
        </section>
      </div>
    </div>
  );
}
