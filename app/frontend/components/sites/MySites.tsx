"use client";

/**
 * Own sites: upload a CSV (or add single sites), the backend predicts a new charging point at each exact
 * location with the live model and runs the business case (POST /api/sites/predict, app/backend/live.py).
 */
import { ArrowDown, ArrowUp, Download, FileUp, Plus, SlidersHorizontal, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { GlassButton } from "@/components/liquid-glass";
import {
  predictSites,
  SitesRequestError,
  type ChargerKey,
  type EnergyPriceMode,
  type SiteInput,
  type SiteRow,
  type SiteRowError,
  type SitesResult,
} from "@/lib/api";
import { fmtChf, fmtKm, fmtParam, fmtPct, fmtYears } from "@/lib/format";
import type { AddressHit } from "@/lib/geocode";
import { shownParams } from "@/lib/params";
import { useDebounced, useMeta } from "@/lib/hooks";
import { S } from "@/lib/strings";
import { ApiError, PageHeader } from "../Chrome";
import { SegmentedControl } from "../SegmentedControl";
import { Slider } from "../Slider";
import { AddressSearch } from "./AddressSearch";

type ChargerChoice = ChargerKey | "all";
interface SitesRequest {
  csv: string | null;
  sites: SiteInput[];
  charger: ChargerChoice;
  params: Record<string, number>;
  energy_prices: EnergyPriceMode;
}
/** Answer of the backend and the request it belongs to. */
interface Answer {
  req: SitesRequest;
  result: SitesResult | null;
  error: string | null;
}
type Col =
  | "name"
  | "charger"
  | "station_points"
  | "pred_occupancy"
  | "map_occupancy"
  | "break_even_occupancy"
  | "break_even_chance"
  | "npv_chf"
  | "payback_years"
  | "nearest_same_kind_km";

const CHARGERS: ChargerKey[] = ["ac_22", "dc_50", "dc_150", "dc_350"];
const MAX_CSV_CHARS = 1_000_000;
const ENERGY_PRICE = "energy_price_chf_kwh";
const NPV_POS = "text-[#1f6aa5] dark:text-[#6aaee0]";
const NPV_NEG = "text-[#b44d00] dark:text-[#f08a3e]";
const field = "h-10 rounded-full border border-[var(--hairline)] bg-[var(--surface)] px-4 text-sm text-fg";
/** Secondary actions: tinted glass in a calm colour (the panels are flat, so clear glass would have nothing to bend). */
const SECONDARY = "border border-[var(--hairline)] bg-[var(--surface-2)] text-fg";

const finite = (v: number | null | undefined): v is number => v !== null && v !== undefined && Number.isFinite(v);

const COLS: { key: Col; num: boolean; fmt: (r: SiteRow) => string }[] = [
  { key: "name", num: false, fmt: (r) => r.name },
  { key: "charger", num: false, fmt: (r) => S.chargersShort[r.charger] ?? r.charger },
  { key: "station_points", num: true, fmt: (r) => (finite(r.station_points) ? String(r.station_points) : S.format.na) },
  { key: "pred_occupancy", num: true, fmt: (r) => fmtPct(r.pred_occupancy, 1) },
  { key: "map_occupancy", num: true, fmt: (r) => fmtPct(r.map_occupancy, 1) },
  { key: "break_even_occupancy", num: true, fmt: (r) => fmtPct(r.break_even_occupancy, 1) },
  { key: "break_even_chance", num: true, fmt: (r) => fmtPct(r.break_even_chance) },
  { key: "npv_chf", num: true, fmt: (r) => fmtChf(r.npv_chf) },
  { key: "payback_years", num: true, fmt: (r) => fmtYears(r.payback_years) },
  { key: "nearest_same_kind_km", num: true, fmt: (r) => fmtKm(r.nearest_same_kind_km) },
];

/** Excel on Windows still writes CSV in Windows-1252: read UTF-8, else fall back. */
async function readText(file: File): Promise<string> {
  const buf = await file.arrayBuffer();
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(buf);
  } catch {
    return new TextDecoder("windows-1252").decode(buf);
  }
}

/** A CSV download; the byte order mark makes Excel read it as UTF-8 (umlauts). */
function saveFile(name: string, text: string) {
  const url = URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const CSV_COLUMNS: (keyof SiteRow)[] = [
  "row",
  "line",
  "name",
  "lat",
  "lon",
  "gemeinde",
  "kanton",
  "cell_id",
  "charger",
  "station_points",
  "pred_occupancy",
  "pred_low",
  "pred_high",
  "map_occupancy",
  "break_even_occupancy",
  "break_even_chance",
  "npv_chf",
  "npv_low",
  "npv_high",
  "payback_years",
  "kwh_per_day",
  "capex_chf",
  "energy_price_chf_kwh",
  "energy_price_source",
  "nearest_same_kind_km",
];

/** Semicolons, so Excel with Swiss settings opens it in columns (decimal point as in de-CH); the upload reads
 *  it back. */
function resultsCsv(rows: SiteRow[], version: string): string {
  const SEP = ";";
  const cell = (v: unknown) => {
    if (v === null || v === undefined) return "";
    const s = String(v);
    return /[";\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const head = [...CSV_COLUMNS, "own_values", "model_version"].join(SEP);
  const body = rows.map((r) => [...CSV_COLUMNS.map((c) => cell(r[c])), cell(r.own.join(" ")), cell(version)].join(SEP));
  return [head, ...body].join("\r\n") + "\r\n";
}

const median = (xs: number[]) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="surface px-4 py-3">
      <div className="text-[12px] font-medium text-fg-2">{label}</div>
      <div className="tabular mt-0.5 text-2xl font-semibold tracking-tight">{value}</div>
      {sub && <div className="text-[12px] text-fg-2">{sub}</div>}
    </div>
  );
}

export default function MySites() {
  const { meta, error, reload } = useMeta();
  const [csv, setCsv] = useState<{ name: string; text: string } | null>(null);
  const [manual, setManual] = useState<SiteInput[]>([]);
  const [charger, setCharger] = useState<ChargerChoice>("dc_150");
  const [energy, setEnergy] = useState<EnergyPriceMode>("municipal");
  const [overrides, setOverrides] = useState<Record<string, number>>({});
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [sort, setSort] = useState<{ key: Col; asc: boolean } | null>(null);
  const [form, setForm] = useState({ name: "", coords: "", points: "" });
  // a new key clears the address field once a site is added
  const [formKey, setFormKey] = useState(0);
  // the name the last picked address filled in: a later address replaces it, a name typed by hand stays
  const autoName = useRef<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const params = useMemo(() => (meta ? { ...meta.defaults, ...overrides } : null), [meta, overrides]);
  const request = useMemo<SitesRequest>(
    () => ({ csv: csv?.text ?? null, sites: manual, charger, params: params ?? {}, energy_prices: energy }),
    [csv, manual, charger, params, energy],
  );
  const dq = useDebounced(request, 250);
  const live = meta?.live;
  // "likely to pay off" uses the same minimum chance as a gap on the map
  const likelyFrom = meta?.gap.min_chance_default ?? 0.6;
  const ready = !!live?.available && params !== null;
  const empty = dq.csv === null && dq.sites.length === 0;
  const tooLarge = dq.csv !== null && dq.csv.length > MAX_CSV_CHARS;
  const send = ready && !empty && !tooLarge;

  useEffect(() => {
    if (!send) return;
    const ctrl = new AbortController();
    predictSites(dq, ctrl.signal)
      .then((r) => setAnswer({ req: dq, result: r, error: null }))
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return;
        const msg =
          e instanceof SitesRequestError
            ? (S.sites.fileErrors[e.code] ?? `${S.app.apiError} (${e.code})`)
            : e instanceof Error
              ? e.message
              : String(e);
        setAnswer({ req: dq, result: null, error: msg });
      });
    return () => ctrl.abort();
  }, [dq, send]);

  // while a new answer is on its way, the last one stays (no flicker); nothing once the input is cleared
  const shown = send ? answer : null;
  const busy = send && answer?.req !== dq;
  const result = shown?.result ?? null;
  const fileError = localError ?? (tooLarge ? S.sites.fileErrors.too_large : (shown?.error ?? null));
  const rows = result?.rows ?? null;
  const sorted = useMemo(() => {
    if (!rows || !sort) return rows;
    const dir = sort.asc ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = a[sort.key];
      const y = b[sort.key];
      if (x === y) return 0;
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x > y ? 1 : -1) * dir;
    });
  }, [rows, sort]);

  const kpis = useMemo(() => {
    if (!rows || !rows.length) return null;
    const chances = rows.map((r) => r.break_even_chance).filter(finite);
    const best = rows.reduce<SiteRow | null>(
      (b, r) => (finite(r.break_even_chance) && (!b || r.break_even_chance > (b.break_even_chance ?? -1)) ? r : b),
      null,
    );
    return {
      sites: new Set(rows.map((r) => r.row)).size,
      likely: chances.filter((c) => c >= likelyFrom).length,
      median: median(rows.map((r) => r.pred_occupancy).filter(finite)),
      best,
    };
  }, [rows, likelyFrom]);

  if (error) return <ApiError message={error} onRetry={reload} />;

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    if (file.size > MAX_CSV_CHARS * 4) {
      setCsv(null);
      setLocalError(S.sites.fileErrors.too_large);
      return;
    }
    setLocalError(null);
    setCsv({ name: file.name, text: await readText(file) });
  };
  const addSite = (e: React.FormEvent) => {
    e.preventDefault();
    if (!form.coords.trim()) return;
    const points = Number(form.points);
    setManual([
      ...manual,
      {
        name: form.name.trim() || `${S.sites.addName} ${manual.length + 1}`,
        coordinates: form.coords.trim(),
        points: form.points.trim() && Number.isFinite(points) ? points : null,
      },
    ]);
    setForm({ name: "", coords: "", points: "" });
    setFormKey((k) => k + 1);
    autoName.current = null;
  };
  const onAddress = (h: AddressHit) => {
    const prev = autoName.current;
    autoName.current = h.label;
    setForm((f) => ({
      ...f,
      coords: `${h.lat.toFixed(5)}, ${h.lon.toFixed(5)}`,
      name: !f.name.trim() || f.name === prev ? h.label : f.name,
    }));
  };
  const clearAll = () => {
    setCsv(null);
    setManual([]);
    setLocalError(null);
    if (fileInput.current) fileInput.current.value = "";
  };
  const toggleSort = (key: Col) =>
    setSort((s) => (s?.key === key ? { key, asc: !s.asc } : { key, asc: key === "name" || key === "charger" }));

  // a row of the file by its line in the file; the added sites come after the file (numbering of the backend)
  const fileRows = result ? result.input_rows - manual.length : 0;
  const rowLabel = (e: SiteRowError) => {
    if (e.line !== null && e.line !== undefined) return S.sites.line(e.line);
    const added = e.row > fileRows ? manual[e.row - fileRows - 1] : undefined;
    return added?.name ?? S.sites.row(e.row);
  };
  const municipal = !!meta?.energy_prices.available && energy === "municipal";
  const hasInput = csv !== null || manual.length > 0;

  return (
    <div className="min-h-screen pb-16">
      <PageHeader meta={meta} />
      <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">{S.sites.title}</h1>
        <p className="mt-1 max-w-3xl text-fg-2">{S.sites.intro}</p>

        {meta && !live?.available && (
          <p role="status" className="surface mt-6 p-4 text-fg-2">
            {S.sites.unavailable}
          </p>
        )}

        {live?.available && (
          <>
            <section aria-labelledby="sites-input" className="mt-6 grid gap-4 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
              <div className="surface p-5">
                <h2 id="sites-input" className="mb-3 text-[15px] font-semibold">
                  {S.sites.inputHeading}
                </h2>
                <label
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDrag(true);
                  }}
                  onDragLeave={() => setDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDrag(false);
                    void onFile(e.dataTransfer.files[0]);
                  }}
                  className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-4 py-7 text-center transition-colors focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--accent)] ${
                    drag ? "border-accent bg-accent/10" : "border-[var(--hairline)] hover:bg-[var(--surface-2)]"
                  }`}
                >
                  <FileUp size={26} aria-hidden className="text-accent-ink" />
                  <span className="text-sm font-semibold">
                    {S.sites.drop} {S.sites.or} <span className="text-accent-ink underline">{S.sites.choose}</span>
                  </span>
                  <input
                    ref={fileInput}
                    type="file"
                    accept=".csv,.txt,text/csv,text/plain"
                    className="sr-only"
                    onChange={(e) => void onFile(e.target.files?.[0])}
                  />
                </label>
                <p className="mt-3 text-[12px] leading-snug text-fg-2">{S.sites.fileHint}</p>
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <GlassButton
                    material="tinted"
                    onClick={() => {
                      setLocalError(null);
                      setCsv({ name: S.sites.exampleName, text: S.sites.example_csv });
                    }}
                    className="bg-accent-ink text-on-accent"
                  >
                    {S.sites.example}
                  </GlassButton>
                  <GlassButton
                    material="tinted"
                    onClick={() => saveFile("sites_template.csv", S.sites.template_csv)}
                    icon={<Download aria-hidden />}
                    iconPosition="start"
                    className={SECONDARY}
                  >
                    {S.sites.template}
                  </GlassButton>
                  {hasInput && (
                    <GlassButton material="tinted" onClick={clearAll} className={SECONDARY}>
                      {S.sites.clear}
                    </GlassButton>
                  )}
                </div>
                {csv && (
                  <p className="mt-3 text-[13px] font-medium">
                    {S.sites.loaded(csv.name, Math.max(0, csv.text.trim().split(/\r?\n/).length - 1))}
                  </p>
                )}
              </div>

              <div className="surface p-5">
                <h2 className="mb-3 text-[15px] font-semibold">{S.sites.addHeading}</h2>
                <form onSubmit={addSite} className="space-y-3">
                  <div>
                    <label htmlFor="add-address" className="mb-1.5 block text-[13px] font-medium">
                      {S.sites.address}
                    </label>
                    <AddressSearch key={formKey} inputClass={`w-full ${field}`} onPick={onAddress} />
                  </div>
                  <div>
                    <label htmlFor="add-coords" className="mb-1.5 block text-[13px] font-medium">
                      {S.sites.addCoords}
                    </label>
                    <input
                      id="add-coords"
                      required
                      className={`tabular w-full ${field}`}
                      placeholder={S.sites.addCoordsPlaceholder}
                      value={form.coords}
                      aria-describedby="add-coords-help"
                      onChange={(e) => setForm({ ...form, coords: e.target.value })}
                    />
                    <p id="add-coords-help" className="mt-1 text-[12px] text-fg-2">
                      {S.sites.addCoordsHelp}
                    </p>
                  </div>
                  <div className="flex gap-3">
                    <div className="min-w-0 flex-1">
                      <label htmlFor="add-name" className="mb-1.5 block text-[13px] font-medium">
                        {S.sites.addName}
                      </label>
                      <input
                        id="add-name"
                        className={`w-full ${field}`}
                        placeholder={S.sites.addNamePlaceholder}
                        value={form.name}
                        onChange={(e) => setForm({ ...form, name: e.target.value })}
                      />
                    </div>
                    <div className="w-24">
                      <label htmlFor="add-points" className="mb-1.5 block text-[13px] font-medium">
                        {S.sites.addPoints}
                      </label>
                      <input
                        id="add-points"
                        type="number"
                        min={1}
                        max={100}
                        step={1}
                        className={`tabular w-full ${field}`}
                        value={form.points}
                        onChange={(e) => setForm({ ...form, points: e.target.value })}
                      />
                    </div>
                  </div>
                  <GlassButton type="submit" material="tinted" icon={<Plus aria-hidden />} iconPosition="start" className={SECONDARY}>
                    {S.sites.add}
                  </GlassButton>
                </form>
                {manual.length > 0 && (
                  <div className="mt-4">
                    <div className="mb-1.5 text-[12px] font-medium text-fg-2">{S.sites.added}</div>
                    <ul className="flex flex-wrap gap-2">
                      {manual.map((m, i) => (
                        <li
                          key={`${m.name}-${i}`}
                          className="flex items-center gap-1 rounded-full bg-[var(--surface-2)] py-1 pl-3 pr-1 text-[13px]"
                        >
                          {m.name}
                          <button
                            type="button"
                            aria-label={S.sites.remove(m.name ?? "")}
                            onClick={() => setManual(manual.filter((_, j) => j !== i))}
                            className="rounded-full p-1 text-fg-2 hover:bg-[var(--hairline)] hover:text-fg"
                          >
                            <X size={13} aria-hidden />
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </section>

            <section className="surface mt-4 flex flex-wrap items-start gap-x-6 gap-y-4 p-4">
              <div className="w-full max-w-md">
                <div className="mb-1.5 text-[13px] font-medium">{S.sites.chargerDefault}</div>
                <SegmentedControl
                  label={S.sites.chargerDefault}
                  size="sm"
                  value={charger}
                  onChange={setCharger}
                  options={[
                    ...CHARGERS.map((c) => ({ value: c as ChargerChoice, label: S.chargersShort[c] })),
                    { value: "all" as ChargerChoice, label: S.sites.allTypes },
                  ]}
                />
                <p className="mt-1.5 text-[12px] text-fg-2">{S.sites.chargerDefaultHelp}</p>
              </div>
              {meta?.energy_prices.available && (
                <div className="w-full max-w-xs">
                  <div className="mb-1.5 text-[13px] font-medium">{S.controls.energyPrices}</div>
                  <SegmentedControl
                    label={S.controls.energyPrices}
                    size="sm"
                    value={energy}
                    onChange={setEnergy}
                    options={[
                      { value: "municipal" as const, label: S.controls.energyMunicipal },
                      { value: "uniform" as const, label: S.controls.energyUniform },
                    ]}
                  />
                </div>
              )}
              <details className="group w-full">
                <summary className="flex w-max cursor-pointer list-none items-center gap-1.5 rounded-full px-1 text-[13px] font-semibold text-accent-ink">
                  <SlidersHorizontal size={14} aria-hidden /> {S.sites.assumptions}
                </summary>
                <p className="mt-1 text-[12px] text-fg-2">{S.sites.assumptionsHelp}</p>
                <div className="mt-3 grid gap-x-8 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
                  {shownParams(meta?.params ?? [])
                    .filter((p) => !(municipal && p.key === ENERGY_PRICE))
                    .map((p) => (
                      <Slider
                        key={p.key}
                        label={S.params[p.key] ?? p.key}
                        value={params?.[p.key] ?? p.default}
                        min={p.min}
                        max={p.max}
                        step={p.step}
                        onChange={(v) => setOverrides({ ...overrides, [p.key]: v })}
                        format={(v) => fmtParam(p.unit, v)}
                      />
                    ))}
                </div>
              </details>
            </section>

            <p role="status" aria-live="polite" className="mt-4 min-h-5 text-[13px] text-fg-2">
              {busy
                ? S.sites.computing
                : result
                  ? S.sites.status(kpis?.sites ?? 0, result.rows.length, Math.round(result.elapsed_ms), result.model_version)
                  : ""}
            </p>

            {fileError && (
              <p role="alert" className="surface mt-2 p-4 text-sm font-medium">
                {fileError}
              </p>
            )}

            {kpis && (
              <div className="mt-2 grid grid-cols-2 gap-3 md:grid-cols-4">
                <Kpi label={S.sites.kpiSites} value={String(kpis.sites)} />
                <Kpi
                  label={S.sites.kpiLikely}
                  value={`${kpis.likely} / ${rows?.length ?? 0}`}
                  sub={S.sites.kpiLikelyNote(Math.round(likelyFrom * 100))}
                />
                <Kpi label={S.sites.kpiMedian} value={fmtPct(kpis.median, 1)} />
                <Kpi
                  label={S.sites.kpiBest}
                  value={fmtPct(kpis.best?.break_even_chance)}
                  sub={kpis.best ? `${kpis.best.name}, ${S.chargersShort[kpis.best.charger]}` : undefined}
                />
              </div>
            )}

            {result && result.errors.length > 0 && (
              <details className="surface mt-4 p-4 text-[13px]" open={result.errors.length <= 5}>
                <summary className="cursor-pointer font-semibold">{S.sites.skipped(result.errors.length)}</summary>
                <ul className="mt-2 space-y-1 text-fg-2">
                  {result.errors.map((e, i) => (
                    <li key={`${e.row}-${e.code}-${i}`}>
                      <span className="font-medium text-fg">{rowLabel(e)}</span>: {S.sites.errors[e.code] ?? e.code}
                      {e.value ? ` («${e.value}»)` : ""}
                    </li>
                  ))}
                </ul>
              </details>
            )}

            <div className="surface mt-4 overflow-x-auto">
              {sorted && sorted.length > 0 && (
                <div className="flex items-center justify-between gap-3 border-b border-[var(--hairline)] px-4 py-2.5">
                  <span className="text-[12px] text-fg-2">{S.sites.sortHint}</span>
                  <GlassButton
                    material="tinted"
                    onClick={() => result && saveFile("ev_gap_sites.csv", resultsCsv(result.rows, result.model_version))}
                    icon={<Download aria-hidden />}
                    iconPosition="start"
                    className="bg-accent-ink text-on-accent"
                  >
                    {S.sites.download}
                  </GlassButton>
                </div>
              )}
              <table className="tabular w-full min-w-[980px] text-[14px]">
                <caption className="sr-only">
                  {S.sites.title}. {S.sites.sortHint}
                </caption>
                <thead>
                  <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
                    {COLS.map((c) => {
                      const active = sort?.key === c.key;
                      return (
                        <th
                          key={c.key}
                          scope="col"
                          aria-sort={active ? (sort.asc ? "ascending" : "descending") : "none"}
                          className={`px-3 py-3 font-semibold ${c.num ? "text-right" : ""}`}
                        >
                          <button
                            type="button"
                            title={S.sites.columnHelp[c.key]}
                            onClick={() => toggleSort(c.key)}
                            className={`inline-flex items-center gap-1 rounded-full px-1 hover:text-fg ${active ? "text-fg" : ""}`}
                          >
                            {S.sites.columns[c.key]}
                            {active && (sort.asc ? <ArrowUp size={13} aria-hidden /> : <ArrowDown size={13} aria-hidden />)}
                          </button>
                        </th>
                      );
                    })}
                    <th scope="col" className="px-3 py-3">
                      <span className="sr-only">{S.sites.openCell}</span>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {sorted?.map((r, i) => (
                    <tr key={`${r.row}-${r.charger}-${i}`} className="border-b border-[var(--hairline)] align-top">
                      {COLS.map((c) => (
                        <td
                          key={c.key}
                          className={`px-3 py-2 ${c.num ? "text-right" : ""} ${c.key === "name" ? "min-w-[11rem]" : "whitespace-nowrap"}`}
                        >
                          {c.key === "name" ? (
                            <>
                              <div className="font-medium">{r.name}</div>
                              <div className="text-[12px] text-fg-2">
                                {r.gemeinde}, {r.kanton}
                              </div>
                            </>
                          ) : c.key === "pred_occupancy" ? (
                            <>
                              <div className="font-semibold">{c.fmt(r)}</div>
                              {finite(r.pred_low) && finite(r.pred_high) && (
                                <div className="text-[12px] text-fg-2">
                                  {S.sites.band(fmtPct(r.pred_low, 1), fmtPct(r.pred_high, 1))}
                                </div>
                              )}
                            </>
                          ) : c.key === "npv_chf" ? (
                            <span className={finite(r.npv_chf) ? (r.npv_chf >= 0 ? NPV_POS : NPV_NEG) : ""}>
                              {c.fmt(r)}
                              {r.own.length > 0 && (
                                <span
                                  className="ml-1 font-semibold text-accent-ink"
                                  title={S.sites.ownList(r.own.map((o) => S.sites.ownNames[o] ?? o).join(", "))}
                                >
                                  *<span className="sr-only">{S.sites.ownList(r.own.map((o) => S.sites.ownNames[o] ?? o).join(", "))}</span>
                                </span>
                              )}
                            </span>
                          ) : c.key === "map_occupancy" ? (
                            <span className="text-fg-2">{c.fmt(r)}</span>
                          ) : (
                            c.fmt(r)
                          )}
                        </td>
                      ))}
                      <td className="px-3 py-2 text-right">
                        <Link
                          href={`/site/?cell=${r.cell_id}&charger=${r.charger}`}
                          aria-label={S.sites.openCellLabel(r.name)}
                          className="whitespace-nowrap rounded-full px-2 py-1 text-[13px] font-semibold text-accent-ink hover:bg-[var(--surface-2)]"
                        >
                          {S.sites.openCell}
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!result && !fileError && !busy && <p className="p-6 text-center text-fg-2">{S.sites.empty}</p>}
              {result && result.rows.length === 0 && <p className="p-6 text-center text-fg-2">{S.sites.empty}</p>}
            </div>
            {rows && rows.some((r) => r.own.length > 0) && (
              <p className="mt-2 text-[12px] text-fg-2">* {S.sites.own}</p>
            )}

            <section aria-labelledby="sites-how" className="mt-8 max-w-3xl">
              <h2 id="sites-how" className="mb-2 text-[15px] font-semibold">
                {S.sites.howHeading}
              </h2>
              <div className="space-y-2 text-[14px] leading-relaxed text-fg-2">
                {S.sites.how.map((p) => (
                  <p key={p.slice(0, 24)}>{p}</p>
                ))}
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
