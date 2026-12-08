import { S } from "./strings";

const nf0 = new Intl.NumberFormat("de-CH", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("de-CH", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const nf2 = new Intl.NumberFormat("de-CH", { maximumFractionDigits: 2, minimumFractionDigits: 2 });
const compact = new Intl.NumberFormat("en-CH", { notation: "compact", maximumFractionDigits: 1 });

const ok = (v: number | null | undefined): v is number => v !== null && v !== undefined && Number.isFinite(v);

export const fmtInt = (v: number | null | undefined) => (ok(v) ? nf0.format(v) : S.format.na);
export const fmt1 = (v: number | null | undefined) => (ok(v) ? nf1.format(v) : S.format.na);
export const fmtKm = (v: number | null | undefined) => (ok(v) ? `${nf1.format(v)} km` : S.format.na);
export const fmt2 = (v: number | null | undefined) => (ok(v) ? nf2.format(v) : S.format.na);
export const fmtPct = (v: number | null | undefined, digits = 0) =>
  ok(v) ? `${(v * 100).toFixed(digits)} %` : S.format.na;
export const fmtChf = (v: number | null | undefined) => (ok(v) ? `${S.format.chf} ${nf0.format(v)}` : S.format.na);
export const fmtChfCompact = (v: number | null | undefined) =>
  ok(v) ? `${S.format.chf} ${compact.format(v)}` : S.format.na;
export const fmtYears = (v: number | null | undefined) => (ok(v) ? `${nf1.format(v)} ${S.format.years}` : S.format.na);

/** Feature values: shares as %, small numbers with decimals, counts as integers. */
export function fmtFeature(key: string, v: number | null | undefined): string {
  if (!ok(v)) return S.format.na;
  if (key.startsWith("share_") || key.endsWith("_share")) return fmtPct(v);
  if (key.endsWith("_km")) return fmt1(v);
  return fmtInt(v);
}

/** Business result values by key. */
export function fmtResult(key: string, v: number | null | undefined): string {
  if (key === "kwh_per_day") return ok(v) ? `${nf0.format(v)} ${S.format.perDay}` : S.format.na;
  if (key === "payback_years") return fmtYears(v);
  if (key === "break_even_occupancy") return fmtPct(v, 1);
  return fmtChf(v);
}

/** Slider values by unit. */
export function fmtParam(unit: string, v: number): string {
  if (unit === "CHF/kWh") return `${nf2.format(v)} CHF/kWh`;
  if (unit === "share") return `${(v * 100).toFixed(v * 100 < 10 && v * 100 % 1 !== 0 ? 1 : 0)} %`;
  if (unit === "years") return `${nf0.format(v)} ${S.format.years}`;
  if (unit === "×") return `${nf2.format(v)} ×`;
  if (unit === "CHF") return `CHF ${nf0.format(v)}`;
  return nf2.format(v);
}
