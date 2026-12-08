/** Typed access to the FastAPI backend. Base URL from NEXT_PUBLIC_API_URL (empty = same origin). */

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");

export type ChargerKey = "ac_22" | "dc_50" | "dc_150" | "dc_350";
export type MetricKey = "gap" | "break_even_chance" | "pred_occupancy" | "npv_chf";
/** Two products on the map: fast charging for operators, coverage for municipalities (docs/methodology.md). */
export type Product = "fast" | "coverage";
export type FastCharger = "dc_50" | "dc_150" | "dc_350";
export type CoverageSolution = "ac_22" | "dc_50" | "dc_150";
/** no_home_work: EVs that can charge neither at home nor at work (main number); no_home: upper bound. */
export type CoverageMeasure = "no_home_work" | "no_home";
export type CoverageMetric = "unserved" | "newly_served" | "stage" | "funding_gap_chf";
export type CoverageStage = "self" | "contribution" | "support";
/** municipal: ElCom tariff of the cell's municipality; uniform: the electricity price slider for all cells */
export type EnergyPriceMode = "municipal" | "uniform";
export type EnergyPriceSource = "municipality" | "canton" | "switzerland" | "uniform";

export interface EnergyPrices {
  available: boolean;
  path?: string;
  year?: number;
  categories?: Record<ChargerKey, string>;
  median_chf_kwh?: Record<ChargerKey, number>;
  fallback_cells?: Record<ChargerKey, { canton: number; switzerland: number }>;
}

export interface ParamSpec {
  key: string;
  default: number;
  min: number;
  max: number;
  step: number;
  unit: string;
}

export interface SchemaReport {
  file: string;
  ok: boolean;
  fatal: boolean;
  missing: string[];
  renamed: Record<string, string>;
  extra: string[];
  type_errors: Record<string, string>;
  warning?: string;
  error?: string;
}

/** Live model for own sites (scripts/live_model.py, bundle data/app/live/). */
export interface LiveInfo {
  available: boolean;
  reason: string | null;
  model_version: string | null;
  created: string | null;
  training_points: number | null;
  max_sites: number;
}

export interface Meta {
  data: {
    cells: { kind: "mock" | "real"; path: string; rows: number };
    predictions: { kind: "mock" | "real"; path: string; rows: number };
  };
  is_mock: boolean;
  business: { kind: "stub" | "real"; path: string };
  model_version: string;
  defaults: Record<string, number>;
  params: ParamSpec[];
  chargers: { key: ChargerKey; label: string; power_kw: number | null }[];
  kantone: string[];
  metrics: MetricKey[];
  features: string[];
  gap: GapSettings;
  energy_prices: EnergyPrices;
  live: LiveInfo;
  coverage: CoverageInfo;
  schema: SchemaReport[];
  schema_ok: boolean | null;
  data_version: string;
}

/** Gap rule: chance to break even (out-of-fold model errors); max_distance_km caps the plan's minimum spacing. */
export interface GapSettings {
  min_chance_default: number;
  min_chance_options: number[];
  max_distance_km: number;
  chance: { available: boolean; path: string | null; points: Record<string, number>; bins: Record<string, number> };
}

/** Coverage for municipalities (app/backend/coverage.py); off with test data. */
export interface CoverageInfo {
  available: boolean;
  reason?: string;
  radii_m?: number[];
  default_radius_m?: number;
  hub_radius_m?: number;
  solutions?: CoverageSolution[];
  min_unserved?: number;
  max_contribution?: number;
  max_plan?: number;
  hectares?: number;
  ev_total?: Record<CoverageMeasure, number>;
}

export interface Geometry {
  version: string;
  n: number;
  cell_id: string[];
  polygons: number[][];
  props: {
    gemeinde: string[];
    kanton: string[];
    pop: (number | null)[];
    cp_total_3x3: (number | null)[];
  };
}

export interface Filters {
  kanton: string | null;
  min_chance: number;
}

export interface Evaluation {
  charger: ChargerKey;
  energy_prices: EnergyPriceMode;
  n: number;
  pred_occupancy: (number | null)[];
  npv_chf: (number | null)[];
  break_even_occupancy: (number | null)[];
  break_even_chance: (number | null)[];
  nearest_same_kind_km: (number | null)[];
  gap: boolean[];
  visible: boolean[];
  kpis: {
    gap_cells: number;
    top50_npv_chf: number;
    top_n: number;
    pop_in_gap: number;
    pop_share_gap: number;
    visible_cells: number;
  };
  elapsed_ms: number;
}

export interface CellDetail {
  cell: {
    cell_id: string;
    gemeinde: string;
    kanton: string;
    bfs_nummer: number | null;
    cell_e: number;
    cell_n: number;
    lat: number | null;
    lon: number | null;
    polygon: number[];
  };
  features: { key: string; value: number | null; kanton_median: number | null; ch_median: number | null }[];
  /** model: inputs of the live model at the cell's new point; cells: columns of the cells table (no live model) */
  features_source?: "model" | "cells";
  predictions: { charger: ChargerKey; pred_occupancy: number | null; pred_low: number | null; pred_high: number | null }[];
  neighbours: {
    cell_id: string;
    de: number;
    dn: number;
    exists: boolean;
    cp_total: number | null;
    cp_ac: number | null;
    cp_dc: number | null;
    cp_kw_sum: number | null;
  }[];
  points: Record<string, string | number | boolean | null>[] | null;
  points_note: string | null;
  model_version: string;
  is_mock: boolean;
}

export type BusinessResult = Record<string, number | null>;

/** robust / at_risk: profitable now; reachable / out_of_reach: loses money now (see business_case.tipping_points). */
export type TippingStatus = "robust" | "at_risk" | "reachable" | "out_of_reach";

export interface TippingPoint {
  parameter: string;
  value: number | null;
  low: number | null;
  high: number | null;
  /** value at which the NPV changes sign; null: never within a meaningful interval */
  tipping_value: number | null;
  status: TippingStatus | null;
  source: string;
}

export interface CrashTest {
  /** share of scenarios with NPV > 0 */
  chance: number | null;
  npv_p10: number | null;
  npv_p50: number | null;
  npv_p90: number | null;
  n_draws: number;
  /** true if the model error was drawn as well */
  model_error: boolean;
}

export interface BusinessCharger {
  charger: ChargerKey;
  available: boolean;
  label?: string;
  power_kw?: number | null;
  occupancy?: number | null;
  occupancy_low?: number | null;
  occupancy_high?: number | null;
  result?: BusinessResult;
  result_low?: BusinessResult | null;
  result_high?: BusinessResult | null;
  break_even_occupancy?: number | null;
  break_even_chance?: number | null;
  nearest_same_kind_km?: number | null;
  tipping_points?: TippingPoint[] | null;
  crash_test?: CrashTest | null;
  energy_price_chf_kwh?: number | null;
  energy_price_source?: EnergyPriceSource;
  energy_price_category?: string | null;
  energy_price_year?: number | null;
}

export interface Business {
  cell_id: string;
  chargers: BusinessCharger[];
  business: "stub" | "real";
  params: Record<string, number>;
  energy_prices: EnergyPriceMode;
}

export interface RankingRow {
  rank: number;
  cell_id: string;
  gemeinde: string;
  kanton: string;
  pop: number | null;
  ev_bev: number | null;
  cp_total: number | null;
  cp_total_3x3: number | null;
  dist_nearest_dc_km: number | null;
  nearest_same_kind_km: number | null;
  pred_occupancy: number | null;
  npv_chf: number | null;
  break_even_occupancy: number | null;
  break_even_chance: number | null;
  gap: boolean;
  lat: number | null;
  lon: number | null;
  energy_price_chf_kwh: number | null;
}

export interface Sources {
  sources: {
    id: string;
    dataset: string;
    use: string;
    granularity: string;
    links: { label: string; url: string }[];
    terms: string;
  }[];
  licence_note: string;
  attributions: string[];
  readme_found: boolean;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, init);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${path}`);
  return (await res.json()) as T;
}

let metaPromise: Promise<Meta> | null = null;
export function getMeta(): Promise<Meta> {
  metaPromise ??= request<Meta>("/api/meta").catch((e) => {
    metaPromise = null;
    throw e;
  });
  return metaPromise;
}

/** Loaded once per session and kept by the browser cache (versioned URL, ETag, max-age). */
let geometryPromise: Promise<Geometry> | null = null;
export function getGeometry(version: string): Promise<Geometry> {
  geometryPromise ??= request<Geometry>(`/api/cells/geometry?v=${encodeURIComponent(version)}`, {
    cache: "force-cache",
  }).catch((e) => {
    geometryPromise = null;
    throw e;
  });
  return geometryPromise;
}

export interface CoverageBody {
  solution: CoverageSolution;
  radius_m: number;
  /** public contribution as a share of the investment, 0–0.5 */
  contribution_share: number;
  params: Record<string, number>;
  filters: Filters;
  energy_prices: EnergyPriceMode;
}

/** Per cell (aligned with the geometry): stage 0 self, 1 contribution, 2 support, -1 no prediction. */
export interface CoverageEvaluation {
  solution: CoverageSolution;
  radius_m: number;
  reach_m: number;
  contribution_share: number;
  contribution_max_chf: number | null;
  capex_chf: number | null;
  min_unserved: number;
  n: number;
  unserved: (number | null)[];
  unserved_upper: (number | null)[];
  newly_served: (number | null)[];
  stage: number[];
  npv_chf: (number | null)[];
  funding_gap_chf: (number | null)[];
  break_even_chance: (number | null)[];
  visible: boolean[];
  kpis: {
    unserved: number;
    unserved_upper: number;
    ev_total: number;
    ev_total_upper: number;
    served_share: number | null;
    served_share_upper: number | null;
    cells_lacking: number;
    sites_worth: number;
    stages: Record<CoverageStage, number>;
    contribution_needed: number;
    support_needed: number;
  };
  elapsed_ms: number;
}

const post = <T,>(path: string, body: unknown, signal?: AbortSignal) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

export const evaluateCoverage = (body: CoverageBody, signal?: AbortSignal) =>
  post<CoverageEvaluation>("/api/coverage", body, signal);

export interface CoveragePick {
  order: number;
  cell_id: string;
  gemeinde: string;
  kanton: string;
  lat: number | null;
  lon: number | null;
  pop: number | null;
  stage: CoverageStage;
  newly_served: number | null;
  occupancy: number | null;
  npv_chf: number | null;
  break_even_chance: number | null;
  funding_gap_chf: number | null;
  contribution_chf: number | null;
  /** other planned sites within the competition radius */
  competes_with: number;
  cost_per_ev: number | null;
}

export interface CoveragePlan {
  solution: CoverageSolution;
  radius_m: number;
  reach_m: number;
  contribution_share: number;
  contribution_max_chf: number | null;
  competition: { kind: "AC" | "DC"; loss: number; radius_km: number };
  picks: CoveragePick[];
  summary: {
    planned: number;
    newly_served: number;
    unserved_before: number;
    unserved_after: number;
    ev_total: number;
    served_share_before: number | null;
    served_share_after: number | null;
    contribution_total: number;
    support_total: number;
    npv_total: number;
    stages: Record<CoverageStage, number>;
  };
  elapsed_ms: number;
}

export const planCoverage = (body: CoverageBody & { n: number }, signal?: AbortSignal) =>
  post<CoveragePlan>("/api/coverage/plan", body, signal);

export interface CellCoverageSolution {
  solution: CoverageSolution;
  reach_m: number;
  available: boolean;
  newly_served: number | null;
  newly_served_upper: number | null;
  occupancy: number | null;
  npv_chf: number | null;
  break_even_chance: number | null;
  stage: CoverageStage | null;
  funding_gap_chf: number | null;
  contribution_chf: number | null;
  contribution_max_chf: number | null;
  capex_chf: number | null;
  cost_per_ev: number | null;
}

export interface CellCoverage {
  cell_id: string;
  gemeinde: string;
  kanton: string;
  radius_m: number;
  unserved: number | null;
  unserved_upper: number | null;
  ev_total: number | null;
  ev_total_upper: number | null;
  contribution_share: number;
  solutions: CellCoverageSolution[];
}

export const getCellCoverage = (id: string, body: Omit<CoverageBody, "solution">) =>
  post<CellCoverage>(`/api/cells/${encodeURIComponent(id)}/coverage`, body);

export function evaluateCells(
  body: { charger: ChargerKey; params: Record<string, number>; filters: Filters; energy_prices: EnergyPriceMode },
  signal?: AbortSignal,
): Promise<Evaluation> {
  return request<Evaluation>("/api/cells/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export const getCell = (id: string) => request<CellDetail>(`/api/cells/${encodeURIComponent(id)}`);

export const getBusiness = (id: string, params: Record<string, number>, energyPrices: EnergyPriceMode) =>
  request<Business>(`/api/cells/${encodeURIComponent(id)}/business`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ params, energy_prices: energyPrices }),
  });

/** Joint plan of several new sites (POST /api/plan). Occupancy, chance and NPV alone (as in the ranking) and with
 * the whole plan built (each site sees the others as competition); competes_with: order of the sites that change it. */
export interface PlanSite {
  cell_id: string;
  gemeinde: string;
  kanton: string;
  lat: number | null;
  lon: number | null;
  pop: number | null;
  occupancy_alone: number | null;
  occupancy: number | null;
  chance_alone: number | null;
  chance: number | null;
  npv_alone: number | null;
  npv: number | null;
  competes_with: number[];
}

export interface PlanResult {
  charger: ChargerKey;
  n: number;
  /** Measured loss of an existing site when a new one of the same kind opens within radius_km. */
  competition: { kind: "AC" | "DC"; loss: number; radius_km: number; source: string };
  min_chance: number;
  min_spacing_km: number;
  picks: (PlanSite & { order: number })[];
  ranking_top: (PlanSite & { rank: number })[];
  summary: {
    planned: number;
    npv_alone: number | null;
    npv: number | null;
    ranking_npv_alone: number | null;
    ranking_npv: number | null;
    ranking_close_pairs: number;
  };
  model_version: string;
  elapsed_ms: number;
}

export function planSites(
  body: {
    charger: ChargerKey;
    n: number;
    min_spacing_km: number;
    params?: Record<string, number>;
    filters: Partial<Filters>;
    energy_prices?: EnergyPriceMode;
  },
  signal?: AbortSignal,
): Promise<PlanResult> {
  return request<PlanResult>("/api/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export type RankingSort = "npv" | "gap" | "chance";

export interface RankingQuery {
  charger: ChargerKey;
  sort: RankingSort;
  kanton: string | null;
  /** null: the backend default (`meta.gap.min_chance_default`) */
  min_chance: number | null;
  gap_only: boolean;
  limit: number;
  params?: Record<string, number>;
}

export function rankingUrl(q: RankingQuery, format: "json" | "csv" = "json"): string {
  const s = new URLSearchParams({
    charger: q.charger,
    sort: q.sort,
    gap_only: String(q.gap_only),
    limit: String(q.limit),
    format,
  });
  if (q.kanton) s.set("kanton", q.kanton);
  if (q.min_chance !== null) s.set("min_chance", String(q.min_chance));
  for (const [k, v] of Object.entries(q.params ?? {})) s.set(k, String(v));
  return `${API_URL}/api/ranking?${s.toString()}`;
}

export const getRanking = (q: RankingQuery) =>
  fetch(rankingUrl(q)).then(async (r) => {
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return (await r.json()) as { count: number; is_mock: boolean; rows: RankingRow[] };
  });

export const getSources = () => request<Sources>("/api/sources");

/** A site as sent to /api/sites/predict (keys as the backend reads them, see app/backend/live.py). */
export interface SiteInput {
  name?: string;
  lat?: number;
  lon?: number;
  e?: number;
  n?: number;
  coordinates?: string;
  charger?: string;
  points?: number | null;
  capex_chf?: number;
  selling_price_chf_kwh?: number;
  energy_price_chf_kwh?: number;
}

export type OwnValue = "capex_chf" | "selling_price_chf_kwh" | "energy_price_chf_kwh";

export interface SiteRow {
  /** row of the input (file rows first, then the added sites) */
  row: number;
  /** line in the uploaded file as a spreadsheet numbers it (header = line 1); null for added sites */
  line: number | null;
  name: string;
  lat: number | null;
  lon: number | null;
  cell_id: string;
  gemeinde: string;
  kanton: string;
  charger: ChargerKey;
  station_points: number | null;
  pred_occupancy: number | null;
  pred_low: number | null;
  pred_high: number | null;
  /** value of the map for the 1 km cell (new point at the residents-weighted centre) */
  map_occupancy: number | null;
  break_even_occupancy: number | null;
  break_even_chance: number | null;
  npv_chf: number | null;
  npv_low: number | null;
  npv_high: number | null;
  payback_years: number | null;
  kwh_per_day: number | null;
  capex_chf: number | null;
  energy_price_chf_kwh: number | null;
  energy_price_source: EnergyPriceSource | "own";
  nearest_same_kind_km: number | null;
  own: OwnValue[];
  input: SiteInput;
}

export interface SiteRowError {
  row: number;
  /** line in the uploaded file; null for added sites */
  line: number | null;
  code: string;
  field?: string;
  value?: string;
}

export interface SitesResult {
  model_version: string;
  rows: SiteRow[];
  errors: SiteRowError[];
  columns: Record<string, string>;
  input_rows: number;
  energy_prices: EnergyPriceMode;
  elapsed_ms: number;
}

/** Error of the whole request (detail.code, e.g. no_coordinate_columns). */
export class SitesRequestError extends Error {
  constructor(
    public code: string,
    public detail: Record<string, unknown>,
  ) {
    super(code);
  }
}

export async function predictSites(
  body: {
    csv?: string | null;
    sites?: SiteInput[];
    charger: ChargerKey | "all";
    params: Record<string, number>;
    energy_prices: EnergyPriceMode;
  },
  signal?: AbortSignal,
): Promise<SitesResult> {
  const res = await fetch(`${API_URL}/api/sites/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    let detail: Record<string, unknown> = {};
    try {
      const j = (await res.json()) as { detail?: unknown };
      if (j.detail && typeof j.detail === "object") detail = j.detail as Record<string, unknown>;
    } catch {
      /* not JSON */
    }
    throw new SitesRequestError(typeof detail.code === "string" ? detail.code : `http_${res.status}`, detail);
  }
  return (await res.json()) as SitesResult;
}

/** Business parameters travel between pages in the query string (only changed values). */
export function paramsToQuery(params: Record<string, number>, defaults: Record<string, number>): string {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (defaults[k] !== v) s.set(k, String(v));
  return s.toString();
}

/** The electricity price mode travels as ?energy_prices=uniform (municipal is the default). */
export function energyPricesToQuery(mode: EnergyPriceMode): string {
  return mode === "uniform" ? "energy_prices=uniform" : "";
}

export function energyPricesFromQuery(q: URLSearchParams): EnergyPriceMode {
  return q.get("energy_prices") === "uniform" ? "uniform" : "municipal";
}

export function paramsFromQuery(q: URLSearchParams, defaults: Record<string, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const k of Object.keys(defaults)) {
    const v = q.get(k);
    if (v !== null && v !== "" && Number.isFinite(Number(v))) out[k] = Number(v);
  }
  return out;
}
