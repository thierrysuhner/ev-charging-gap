"use client";

import { ArrowLeft, MapPin } from "lucide-react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import {
  energyPricesFromQuery,
  getBusiness,
  getCell,
  paramsFromQuery,
  type Business,
  type BusinessCharger,
  type CellDetail,
  type ChargerKey,
} from "@/lib/api";
import { fmtFeature, fmtKm, fmtParam, fmtPct, fmtResult } from "@/lib/format";
import { useMeta } from "@/lib/hooks";
import { S } from "@/lib/strings";
import { ApiError, PageHeader } from "../Chrome";
import { SegmentedControl } from "../SegmentedControl";
import { Robustness } from "./Robustness";
import { OccupancyChart } from "./SiteCharts";

const RESULT_ROWS = [
  "kwh_per_day",
  "revenue_chf_y",
  "energy_cost_chf_y",
  "opex_chf_y",
  "capex_chf",
  "annuity_chf_y",
  "profit_chf_y",
  "payback_years",
  "npv_chf",
  "break_even_occupancy",
];
const CHARGERS: ChargerKey[] = ["ac_22", "dc_50", "dc_150", "dc_350"];
const ENERGY_PRICE = "energy_price_chf_kwh";

function Card({ title, note, children, className = "" }: { title: string; note?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={`surface p-5 sm:p-6 ${className}`}>
      <h2 className="text-[17px] font-semibold tracking-tight">{title}</h2>
      {note && <p className="mb-4 mt-0.5 text-[13px] text-fg-2">{note}</p>}
      {!note && <div className="mb-4" />}
      {children}
    </section>
  );
}

const NPV_TONE = (v: number | null | undefined) =>
  v == null ? "" : v >= 0 ? "text-[#1f6aa5] dark:text-[#6aaee0]" : "text-[#b44d00] dark:text-[#f08a3e]";

/** The answer per charger type: chance to break even, net present value and payback. */
function Answer({ rows, minChance }: { rows: BusinessCharger[]; minChance: number | null }) {
  return (
    <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {rows.map((c) => {
        const chance = c.available ? c.break_even_chance : null;
        const gap = minChance !== null && chance != null && chance >= minChance - 1e-9;
        const npv = c.available ? c.result?.npv_chf : null;
        return (
          <li key={c.charger} className={`surface p-5 ${gap ? "ring-2 ring-gap" : ""}`}>
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-[15px] font-semibold">{S.chargers[c.charger]}</h3>
              {gap && (
                <span className="rounded-full bg-gap/30 px-2.5 py-0.5 text-[12px] font-semibold text-[#6b4100] dark:text-[#ffd27a]">
                  {S.site.gap}
                </span>
              )}
            </div>
            <div className="mt-3 text-[12px] font-medium text-fg-2">{S.results.break_even_chance}</div>
            <div className="tabular text-3xl font-semibold tracking-tight">{fmtPct(chance)}</div>
            <dl className="mt-3 grid grid-cols-2 gap-2 text-[13px]">
              <div>
                <dt className="text-fg-2">{S.metrics.npv_chf}</dt>
                <dd className={`tabular font-semibold ${NPV_TONE(npv)}`}>{c.available ? fmtResult("npv_chf", npv) : S.format.na}</dd>
              </div>
              <div>
                <dt className="text-fg-2">{S.results.payback_years}</dt>
                <dd className="tabular font-semibold">
                  {c.available ? fmtResult("payback_years", c.result?.payback_years) : S.format.na}
                </dd>
              </div>
            </dl>
          </li>
        );
      })}
    </ul>
  );
}

export default function SiteDetail() {
  const q = useSearchParams();
  const cellId = q.get("cell");
  const { meta, error, reload } = useMeta();
  const [detail, setDetail] = useState<CellDetail | null>(null);
  const [biz, setBiz] = useState<Business | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const initialCharger = (CHARGERS as string[]).includes(q.get("charger") ?? "") ? (q.get("charger") as ChargerKey) : "ac_22";
  const [focusCharger, setFocusCharger] = useState<ChargerKey>(initialCharger);
  const params = useMemo(() => (meta ? paramsFromQuery(q, meta.defaults) : {}), [meta, q]);
  const energyPrices = useMemo(() => energyPricesFromQuery(q), [q]);
  // a cell is a gap from this chance on: as set on the map, else the default
  const minChanceQ = Number(q.get("min_chance") ?? NaN);
  const minChance = minChanceQ > 0 && minChanceQ < 1 ? minChanceQ : (meta?.gap.min_chance_default ?? null);

  useEffect(() => {
    if (!cellId || !meta) return;
    let alive = true;
    Promise.all([getCell(cellId), getBusiness(cellId, params, energyPrices)])
      .then(([d, b]) => {
        if (!alive) return;
        setDetail(d);
        setBiz(b);
        setFailed(null);
      })
      .catch((e: Error) => alive && setFailed(e.message));
    return () => {
      alive = false;
    };
  }, [cellId, meta, params, energyPrices]);

  if (error) return <ApiError message={error} onRetry={reload} />;

  const focusRow = biz?.chargers.find((c) => c.charger === focusCharger);
  const centre = detail?.neighbours.find((n) => n.de === 0 && n.dn === 0);
  const priceYear = biz?.chargers.find((c) => c.energy_price_year)?.energy_price_year ?? null;

  return (
    <div className="min-h-screen pb-16">
      <PageHeader meta={meta} />
      <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
        <Link
          href={cellId ? `/?cell=${encodeURIComponent(cellId)}` : "/"}
          className="inline-flex items-center gap-1.5 rounded-full px-2 py-1 text-[13px] font-semibold text-accent-ink hover:bg-[var(--hairline)]"
        >
          <ArrowLeft size={15} aria-hidden /> {S.site.back}
        </Link>

        {!cellId && <p className="surface mt-4 p-6 text-fg-2">{S.site.noCell}</p>}
        {failed && <p className="surface mt-4 p-6 text-fg-2">{failed.startsWith("404") ? S.site.notFound : failed}</p>}

        {detail && biz && (
          <>
            <div className="mb-6 mt-3 flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
                  {detail.cell.gemeinde} <span className="font-light text-fg-2">{detail.cell.kanton}</span>
                </h1>
                {detail.cell.lat !== null && (
                  <p className="tabular mt-1 flex items-center gap-1 text-[13px] text-fg-2">
                    <MapPin size={14} aria-hidden />
                    {detail.cell.lat.toFixed(4)}° N, {detail.cell.lon?.toFixed(4)}° E | LV95 {detail.cell.cell_e * 1000} /{" "}
                    {detail.cell.cell_n * 1000}
                  </p>
                )}
              </div>
              <div className="max-w-xl">
                <div className="mb-1 text-[12px] font-semibold uppercase tracking-[0.06em] text-fg-2">{S.site.assumptions}</div>
                <ul className="flex flex-wrap gap-1.5">
                  {meta?.params.map((p) => (
                    <li key={p.key} className="tabular rounded-full bg-[var(--surface-2)] px-3 py-1 text-[12px]">
                      {S.params[p.key] ?? p.key}:{" "}
                      <strong className="font-semibold">
                        {p.key === ENERGY_PRICE && biz.energy_prices === "municipal" && priceYear
                          ? S.site.energyAssumption(priceYear)
                          : fmtParam(p.unit, biz.params[p.key] ?? p.default)}
                      </strong>
                    </li>
                  ))}
                </ul>
              </div>
            </div>

            <section aria-labelledby="answer-heading" className="mb-5">
              <h2 id="answer-heading" className="text-[17px] font-semibold tracking-tight">
                {S.site.business}
              </h2>
              <p className="mb-4 mt-0.5 text-[13px] text-fg-2">{S.site.businessNote}</p>
              <Answer rows={biz.chargers} minChance={minChance} />
            </section>

            <div className="grid gap-5 lg:grid-cols-2">
              <Card title={S.site.occupancy} className="lg:col-span-2">
                <OccupancyChart rows={biz.chargers} />
              </Card>

              <Card title={S.site.robustness} className="lg:col-span-2">
                <div className="mb-5 max-w-md">
                  <SegmentedControl
                    label={S.controls.charger}
                    size="sm"
                    value={focusCharger}
                    onChange={setFocusCharger}
                    options={CHARGERS.map((c) => ({ value: c, label: S.chargersShort[c] }))}
                  />
                </div>
                {focusRow?.available && <Robustness row={focusRow} />}
              </Card>

              <section className="surface p-5 sm:p-6 lg:col-span-2">
                <details>
                  <summary className="cursor-pointer text-[17px] font-semibold tracking-tight">{S.site.fullCase}</summary>
                  <div className="mt-4 overflow-x-auto">
                    <table className="tabular w-full min-w-[640px] text-[14px]">
                      <caption className="sr-only">{S.site.fullCase}</caption>
                      <thead>
                        <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
                          <th scope="col" className="py-2 pr-4 font-medium" />
                          {biz.chargers.map((c) => (
                            <th key={c.charger} scope="col" className="px-3 py-2 text-right font-semibold text-fg">
                              {S.chargers[c.charger]}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        <tr className="border-b border-[var(--hairline)]">
                          <th scope="row" className="py-2 pr-4 text-left font-medium text-fg-2">
                            {S.site.energyPrice}
                          </th>
                          {biz.chargers.map((c) => (
                            <td key={c.charger} className="px-3 py-2 text-right">
                              {c.available && c.energy_price_chf_kwh != null ? fmtParam("CHF/kWh", c.energy_price_chf_kwh) : S.format.na}
                            </td>
                          ))}
                        </tr>
                        {RESULT_ROWS.map((k) => (
                          <tr key={k} className={`border-b border-[var(--hairline)] ${k === "npv_chf" ? "font-semibold" : ""}`}>
                            <th scope="row" className="py-2 pr-4 text-left font-medium text-fg-2">
                              {S.results[k]}
                            </th>
                            {biz.chargers.map((c) => {
                              const v = c.result?.[k];
                              const tone = k === "npv_chf" || k === "profit_chf_y" ? NPV_TONE(v ?? 0) : "";
                              return (
                                <td key={c.charger} className={`px-3 py-2 text-right ${tone}`}>
                                  {fmtResult(k, v)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                        <tr className="border-b border-[var(--hairline)]">
                          <th scope="row" className="py-2 pr-4 text-left font-medium text-fg-2">
                            {S.results.nearest_same_kind_km}
                          </th>
                          {biz.chargers.map((c) => (
                            <td key={c.charger} className="px-3 py-2 text-right">
                              {c.available ? fmtKm(c.nearest_same_kind_km) : S.format.na}
                            </td>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </details>
              </section>

              <Card title={S.site.features} note={detail.features_source === "model" ? S.site.featuresNote : undefined}>
                <div className="overflow-x-auto">
                  <table className="tabular w-full text-[13px]">
                    <caption className="sr-only">{S.site.features}</caption>
                    <thead>
                      <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
                        <th scope="col" className="py-2 pr-3 font-medium">{S.site.feature}</th>
                        <th scope="col" className="px-2 py-2 text-right font-semibold text-fg">{S.site.value}</th>
                        <th scope="col" className="px-2 py-2 text-right font-medium">{S.site.kantonMedian}</th>
                        <th scope="col" className="px-2 py-2 text-right font-medium">{S.site.chMedian}</th>
                        <th scope="col" className="w-24 py-2 pl-2"><span className="sr-only">comparison</span></th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.features.map((f) => {
                        const m = Math.max(f.value ?? 0, f.kanton_median ?? 0, f.ch_median ?? 0, 1e-9);
                        const w = (v: number | null) => `${Math.max(2, ((v ?? 0) / m) * 100)}%`;
                        return (
                          <tr key={f.key} className="border-b border-[var(--hairline)]">
                            <th scope="row" className="py-1.5 pr-3 text-left font-medium text-fg-2">{S.features[f.key] ?? f.key}</th>
                            <td className="px-2 py-1.5 text-right font-semibold">{fmtFeature(f.key, f.value)}</td>
                            <td className="px-2 py-1.5 text-right text-fg-2">{fmtFeature(f.key, f.kanton_median)}</td>
                            <td className="px-2 py-1.5 text-right text-fg-2">{fmtFeature(f.key, f.ch_median)}</td>
                            <td className="py-1.5 pl-2" aria-hidden>
                              <div className="space-y-0.5">
                                <div className="h-1.5 rounded-full bg-accent" style={{ width: w(f.value) }} />
                                <div className="h-1 rounded-full bg-fg-2/50" style={{ width: w(f.kanton_median) }} />
                                <div className="h-1 rounded-full bg-fg-2/25" style={{ width: w(f.ch_median) }} />
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Card>

              <Card title={S.site.nearby}>
                <ul className="mx-auto grid max-w-sm grid-cols-3 gap-2" aria-label={S.site.nearby}>
                  {detail.neighbours.map((n) => {
                    const isCentre = n.de === 0 && n.dn === 0;
                    return (
                      <li
                        key={n.cell_id}
                        className={`aspect-square rounded-2xl p-2.5 ${
                          isCentre ? "bg-accent-ink text-on-accent" : n.exists ? "bg-[var(--surface-2)]" : "bg-transparent ring-1 ring-dashed ring-[var(--hairline)]"
                        }`}
                      >
                        {n.exists && (
                          <Link href={`/site/?cell=${n.cell_id}`} className="flex h-full flex-col justify-between rounded-xl">
                            <span className={`text-[10px] ${isCentre ? "" : "text-fg-2"}`}>
                              {isCentre ? S.site.value : S.site.direction(n.dn, n.de)}
                            </span>
                            <span className="tabular text-2xl font-light leading-none">{n.cp_total ?? "–"}</span>
                            <span className={`tabular text-[10px] ${isCentre ? "" : "text-fg-2"}`}>
                              AC {n.cp_ac ?? 0}, DC {n.cp_dc ?? 0}
                            </span>
                          </Link>
                        )}
                      </li>
                    );
                  })}
                </ul>
                <h3 className="mb-2 mt-5 text-[13px] font-semibold">{S.site.pointsList}</h3>
                {detail.points?.length ? (
                  <ul className="max-h-56 space-y-1 overflow-y-auto text-[12px]">
                    {detail.points.map((p, i) => (
                      <li key={i} className="flex justify-between gap-3 border-b border-[var(--hairline)] py-1">
                        <span>
                          {[p.operator, p.city].filter(Boolean).map(String).join(", ")}
                        </span>
                        <span className="tabular text-fg-2">
                          {p.max_power_kw ? `${p.max_power_kw} kW` : ""} {p.dc ? "DC" : "AC"}
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-[12px] text-fg-2">
                    {detail.points_note ?? `${centre?.cp_total ?? 0} points in this cell.`}
                  </p>
                )}
              </Card>
            </div>
          </>
        )}
        {!detail && !failed && cellId && <p className="mt-10 text-center text-fg-2">{S.app.loading}</p>}
      </main>
    </div>
  );
}
