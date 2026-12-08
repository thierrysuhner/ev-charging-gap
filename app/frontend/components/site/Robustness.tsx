"use client";

/** Crash test of one site: Monte Carlo summary and tipping points (business_case.crash_test / tipping_points). */
import type { BusinessCharger, CrashTest, TippingPoint, TippingStatus } from "@/lib/api";
import { fmtChf, fmtInt, fmtParam, fmtPct } from "@/lib/format";
import { S } from "@/lib/strings";

const NPV_POS = "text-[#1f6aa5] dark:text-[#6aaee0]";
const NPV_NEG = "text-[#b44d00] dark:text-[#f08a3e]";

const STATUS_STYLE: Record<TippingStatus, string> = {
  robust: "bg-[#2c7bb6]/15 text-[#1f6aa5] dark:text-[#8cc4ec]",
  at_risk: "bg-gap/30 text-[#6b4100] dark:text-[#ffd27a]",
  reachable: "bg-accent/15 text-accent-ink",
  out_of_reach: "bg-[#e66101]/15 text-[#a34600] dark:text-[#f5a066]",
};

const finite = (v: number | null | undefined): v is number => v !== null && v !== undefined && Number.isFinite(v);

/** Values of the tipping-point table in the unit of each assumption. */
function fmtValue(parameter: string, v: number | null | undefined): string {
  if (!finite(v)) return S.format.na;
  switch (parameter) {
    case "occupancy":
    case "occupancy_growth":
      return fmtPct(v, 1);
    case "charging_share":
      return fmtPct(v);
    case "selling_price_chf_kwh":
    case "energy_price_chf_kwh":
      return fmtParam("CHF/kWh", v);
    case "capex_chf":
    case "opex_chf_y":
      return fmtChf(v);
    case "ramp_up_scale":
      return fmtParam("×", v);
    default:
      return String(v);
  }
}

const npvTone = (v: number | null | undefined) => (finite(v) ? (v >= 0 ? NPV_POS : NPV_NEG) : "");

/** Monte Carlo summary in one line: share of scenarios that break even and the NPV spread. */
export function CrashTestSummary({ crash }: { crash: CrashTest }) {
  const c = S.site.crash;
  const npv = (v: number | null | undefined, label: string) => (
    <>
      <span className={`font-semibold ${npvTone(v)}`}>{fmtChf(v)}</span> {label}
    </>
  );
  return (
    <section aria-labelledby="crash-heading">
      <h3 id="crash-heading" className="mb-1 text-[15px] font-semibold">
        {c.heading}
      </h3>
      <p className="tabular text-[14px]">
        <strong className="font-semibold">{c.breaksEven(fmtPct(crash.chance))}</strong> {c.ofScenarios(fmtInt(crash.n_draws))}{" "}
        {c.npv}: {npv(crash.npv_p10, c.p10)}, {npv(crash.npv_p50, c.p50)}, {npv(crash.npv_p90, c.p90)}.
      </p>
      {!crash.model_error && <p className="mt-1 text-[12px] text-fg-2">{c.noModelError}</p>}
    </section>
  );
}

/** Plausible range (bar), value in use (dot) and tipping point (dashed line) on a common scale. */
function RangeTrack({ row }: { row: TippingPoint }) {
  const pts = [row.low, row.high, row.value, row.tipping_value].filter(finite);
  if (!pts.length) return null;
  let lo = Math.min(...pts);
  let hi = Math.max(...pts);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
  lo -= pad;
  hi += pad;
  const x = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  return (
    <div className="relative h-5 w-40" aria-hidden>
      <div className="absolute inset-x-0 top-1/2 h-px bg-[var(--hairline)]" />
      {finite(row.low) && finite(row.high) && (
        <div
          className="absolute top-1/2 h-2.5 -translate-y-1/2 rounded-full bg-accent/30"
          style={{ left: x(row.low), width: `calc(${x(row.high)} - ${x(row.low)})` }}
        />
      )}
      {finite(row.tipping_value) && (
        <div className="absolute top-0 h-5 border-l-2 border-dashed border-fg" style={{ left: x(row.tipping_value) }} />
      )}
      {finite(row.value) && (
        <div
          className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--surface)] bg-accent shadow"
          style={{ left: x(row.value) }}
        />
      )}
    </div>
  );
}

export function TippingPoints({ rows }: { rows: TippingPoint[] }) {
  const t = S.site.tipping;
  return (
    <section aria-labelledby="tipping-heading">
      <h3 id="tipping-heading" className="text-[15px] font-semibold">
        {t.heading}
      </h3>
      <p className="mb-3 mt-0.5 text-[12px] text-fg-2">{t.note}</p>
      <div className="overflow-x-auto">
        <table className="tabular w-full min-w-[720px] text-[13px]">
          <caption className="sr-only">{t.heading}</caption>
          <thead>
            <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
              <th scope="col" className="py-2 pr-3 font-medium">{t.assumption}</th>
              <th scope="col" className="px-2 py-2 text-right font-medium">{t.inUse}</th>
              <th scope="col" className="px-2 py-2 text-right font-medium">{t.range}</th>
              <th scope="col" className="px-2 py-2 text-right font-semibold text-fg">{t.tipsAt}</th>
              <th scope="col" className="px-3 py-2 font-medium">
                <span className="sr-only">{t.chart}</span>
              </th>
              <th scope="col" className="py-2 pl-2 font-medium">{t.status}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.parameter} className="border-b border-[var(--hairline)]">
                <th scope="row" className="py-1.5 pr-3 text-left font-medium text-fg-2">
                  {S.tippingParams[r.parameter] ?? r.parameter}
                </th>
                <td className="px-2 py-1.5 text-right">{fmtValue(r.parameter, r.value)}</td>
                <td className="px-2 py-1.5 text-right text-fg-2" title={r.source}>
                  {finite(r.low) && finite(r.high)
                    ? `${fmtValue(r.parameter, r.low)} – ${fmtValue(r.parameter, r.high)}`
                    : r.parameter === "occupancy"
                      ? t.band
                      : S.format.na}
                </td>
                <td className="px-2 py-1.5 text-right font-semibold">
                  {finite(r.tipping_value) ? fmtValue(r.parameter, r.tipping_value) : t.never}
                </td>
                <td className="px-3 py-1.5">
                  <RangeTrack row={r} />
                </td>
                <td className="py-1.5 pl-2">
                  {r.status && (
                    <span className={`inline-block whitespace-nowrap rounded-full px-2.5 py-0.5 text-[12px] font-semibold ${STATUS_STYLE[r.status]}`}>
                      {t.statusLabel[r.status]}
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-[12px] text-fg-2">{t.legend}</p>
      <p className="mt-1 text-[12px] text-fg-2">{t.rangeNote}</p>
    </section>
  );
}

/** Everything about the robustness of one charger type at this site. */
export function Robustness({ row }: { row: BusinessCharger }) {
  return (
    <div className="space-y-7">
      {row.crash_test && <CrashTestSummary crash={row.crash_test} />}
      {row.tipping_points && row.tipping_points.length > 0 && <TippingPoints rows={row.tipping_points} />}
    </div>
  );
}
