/** Fill colour per cell for the selected metric + the legend that goes with it. */
import type { CoverageEvaluation, CoverageMetric, Evaluation, Geometry, MetricKey } from "./api";
import { diverging, HIDDEN, muted, sequential, STAGE_COLORS, type RGBA } from "./colors";
import { fmtChfCompact, fmtInt, fmtPct } from "./format";

export interface Legend {
  kind: "gap" | "sequential" | "diverging" | "stages";
  scale: "viridis" | "mako" | "npv";
  min: string;
  max: string;
  mid?: string;
}

function quantile(values: number[], q: number): number {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(q * (s.length - 1))))];
}

export function computeColors(
  metric: MetricKey,
  geo: Geometry,
  ev: Evaluation | null,
  dark: boolean,
): { colors: Uint8Array; legend: Legend; gapIndices: number[] } {
  const n = geo.n;
  const out = new Uint8Array(n * 4);
  const set = (i: number, c: RGBA) => out.set(c, i * 4);
  const visible = (i: number) => (ev ? ev.visible[i] : true);
  const faint: RGBA = dark ? [154, 166, 184, 14] : [91, 102, 120, 12];
  const gapIndices: number[] = [];
  if (ev) for (let i = 0; i < n; i++) if (ev.gap[i]) gapIndices.push(i);

  if (metric === "gap") {
    const m = muted(dark);
    for (let i = 0; i < n; i++) set(i, visible(i) ? m : HIDDEN);
    return { colors: out, legend: { kind: "gap", scale: "npv", min: "", max: "" }, gapIndices };
  }

  if (metric === "npv_chf") {
    const vals = (ev?.npv_chf ?? []).filter((v, i): v is number => v !== null && visible(i));
    const s = Math.max(Math.abs(quantile(vals, 0.02)), Math.abs(quantile(vals, 0.98)), 1);
    for (let i = 0; i < n; i++) {
      const v = ev?.npv_chf[i];
      if (!visible(i)) set(i, HIDDEN);
      else if (v === null || v === undefined) set(i, faint);
      else set(i, diverging(Math.max(-1, Math.min(1, v / s)), dark, 205));
    }
    return {
      colors: out,
      legend: { kind: "diverging", scale: "npv", min: `−${fmtChfCompact(s)}`, mid: "0", max: `+${fmtChfCompact(s)}` },
      gapIndices,
    };
  }

  if (metric === "break_even_chance") {
    for (let i = 0; i < n; i++) {
      const v = ev?.break_even_chance[i];
      if (!visible(i)) set(i, HIDDEN);
      else if (v === null || v === undefined) set(i, faint);
      else set(i, sequential(v, "viridis", dark, 195));
    }
    return { colors: out, legend: { kind: "sequential", scale: "viridis", min: "0 %", max: "100 %" }, gapIndices };
  }

  // pred_occupancy
  const vals = (ev?.pred_occupancy ?? []).filter((v, i): v is number => v !== null && visible(i));
  const hi = Math.max(quantile(vals, 0.99), 0.05);
  for (let i = 0; i < n; i++) {
    const v = ev?.pred_occupancy[i];
    if (!visible(i)) set(i, HIDDEN);
    else if (v === null || v === undefined) set(i, faint);
    else set(i, sequential(v / hi, "viridis", dark, 195));
  }
  return { colors: out, legend: { kind: "sequential", scale: "viridis", min: "0 %", max: `≥ ${fmtPct(hi)}` }, gapIndices };
}

/** Colours of the coverage view: counts on a log scale, funding stages as categories, the funding gap linear. */
export function computeCoverageColors(
  metric: CoverageMetric,
  geo: Geometry,
  cv: CoverageEvaluation | null,
  dark: boolean,
): { colors: Uint8Array; legend: Legend } {
  const n = geo.n;
  const out = new Uint8Array(n * 4);
  const set = (i: number, c: RGBA) => out.set(c, i * 4);
  const visible = (i: number) => (cv ? cv.visible[i] : true);
  const faint: RGBA = dark ? [154, 166, 184, 14] : [91, 102, 120, 12];
  const min = cv?.min_unserved ?? 10;
  const worth = (i: number) => (cv?.newly_served[i] ?? 0) >= min && (cv?.stage[i] ?? -1) >= 0;

  if (metric === "stage") {
    for (let i = 0; i < n; i++) {
      if (!visible(i)) set(i, HIDDEN);
      else if (!cv || !worth(i)) set(i, faint);
      else set(i, STAGE_COLORS[cv.stage[i]]);
    }
    return { colors: out, legend: { kind: "stages", scale: "npv", min: "", max: "" } };
  }

  if (metric === "funding_gap_chf") {
    const vals = (cv?.funding_gap_chf ?? []).filter((v, i): v is number => v !== null && visible(i) && worth(i));
    const hi = Math.max(quantile(vals, 0.95), 1000);
    for (let i = 0; i < n; i++) {
      const v = cv?.funding_gap_chf[i];
      if (!visible(i)) set(i, HIDDEN);
      else if (v === null || v === undefined || !worth(i)) set(i, faint);
      else set(i, sequential(1 - Math.min(1, v / hi), "viridis", dark, 200));
    }
    return { colors: out, legend: { kind: "sequential", scale: "viridis", min: `≥ ${fmtChfCompact(hi)}`, max: "0" } };
  }

  const src = metric === "unserved" ? cv?.unserved : cv?.newly_served;
  const vals = (src ?? []).filter((v, i): v is number => v !== null && v >= 1 && visible(i));
  const hi = Math.max(quantile(vals, 0.99), 10);
  const lhi = Math.log1p(hi);
  for (let i = 0; i < n; i++) {
    const v = src?.[i];
    if (!visible(i)) set(i, HIDDEN);
    else if (v === null || v === undefined || v < 1) set(i, faint);
    else set(i, sequential(Math.log1p(v) / lhi, metric === "unserved" ? "mako" : "viridis", dark, 200));
  }
  return {
    colors: out,
    legend: { kind: "sequential", scale: metric === "unserved" ? "mako" : "viridis", min: "1", max: `≥ ${fmtInt(hi)}` },
  };
}
