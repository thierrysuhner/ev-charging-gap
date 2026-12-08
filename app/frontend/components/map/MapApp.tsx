"use client";

import { AnimatePresence, motion } from "framer-motion";
import { SlidersHorizontal, X } from "lucide-react";
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { GlassButton } from "@/components/liquid-glass";
import {
  energyPricesToQuery,
  evaluateCells,
  evaluateCoverage,
  getGeometry,
  paramsToQuery,
  planCoverage,
  type CoverageBody,
  type CoverageEvaluation,
  type CoverageMetric,
  type CoveragePlan,
  type CoverageSolution,
  type Evaluation,
  type FastCharger,
  type Geometry,
  type MetricKey,
} from "@/lib/api";
import { computeColors, computeCoverageColors } from "@/lib/cellColors";
import { useDebounced, useMeta } from "@/lib/hooks";
import { keepShown } from "@/lib/params";
import { usePrefs } from "@/lib/prefs";
import { S } from "@/lib/strings";
import { ApiError, DemoBanner } from "../Chrome";
import { SegmentedControl } from "../SegmentedControl";
import type { MapCanvasHandle } from "./MapCanvas";
import { CoverageDetailPanel, CoverageKpiBar, CoveragePlanSection, CoverageTooltip } from "./CoverageOverlays";
import { CellTooltip, DetailPanel, KpiBar, LegendChips, ZoomControls } from "./Overlays";
import { FAST_CHARGERS, Sidebar, type Controls } from "./Sidebar";

const MapCanvas = dynamic(() => import("./MapCanvas"), { ssr: false });

const STORE_KEY = "evgap-controls";
const METRIC_ORDER: MetricKey[] = ["gap", "break_even_chance", "pred_occupancy", "npv_chf"];
const COVERAGE_METRICS: CoverageMetric[] = ["unserved", "newly_served", "stage", "funding_gap_chf"];

/** Request of the coverage view from the controls (no distance or residents filter there). */
function coverageBody(c: Controls): CoverageBody {
  return {
    solution: c.solution,
    radius_m: c.radiusM,
    contribution_share: c.contributionShare,
    // the contribution (a share of the investment) takes the place of the subsidy per point
    params: { ...c.params, grant_chf: 0 },
    filters: { kanton: c.kanton, min_chance: c.minChance },
    energy_prices: c.energyPrices,
  };
}

function useIsWide() {
  const [wide, setWide] = useState(true);
  useEffect(() => {
    const m = window.matchMedia("(min-width: 1024px)");
    const on = () => setWide(m.matches);
    on();
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return wide;
}

export default function MapApp() {
  const { meta, error, reload } = useMeta();
  const { dark, reducedMotion } = usePrefs();
  const wide = useIsWide();
  const [geo, setGeo] = useState<Geometry | null>(null);
  const [geoError, setGeoError] = useState<string | null>(null);
  const [controls, setControls] = useState<Controls | null>(null);
  const [metric, setMetric] = useState<MetricKey>("gap");
  const [covMetric, setCovMetric] = useState<CoverageMetric>("unserved");
  const [evaluated, setEvaluated] = useState<{ key: string; ev: Evaluation } | null>(null);
  const ev = evaluated?.ev ?? null;
  const [covEvaluated, setCovEvaluated] = useState<{ key: string; cv: CoverageEvaluation } | null>(null);
  const cv = covEvaluated?.cv ?? null;
  const [planN, setPlanN] = useState(10);
  const [planOn, setPlanOn] = useState(false);
  const [plan, setPlan] = useState<{ key: string; data: CoveragePlan } | null>(null);
  const [hover, setHover] = useState<{ index: number; x: number; y: number } | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const mapRef = useRef<MapCanvasHandle>(null);

  // controls: defaults from /api/meta, then whatever the user set in this tab
  useEffect(() => {
    if (!meta || controls) return;
    let saved: Partial<Controls> = {};
    try {
      saved = JSON.parse(sessionStorage.getItem(STORE_KEY) ?? "{}");
    } catch {
      /* ignore */
    }
    const cov = meta.coverage;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- initialise once meta has arrived
    setControls({
      product: saved.product === "coverage" && cov.available ? "coverage" : "fast",
      charger: FAST_CHARGERS.includes(saved.charger as FastCharger) ? (saved.charger as FastCharger) : "dc_150",
      solution: (cov.solutions ?? []).includes(saved.solution as CoverageSolution)
        ? (saved.solution as CoverageSolution)
        : "ac_22",
      radiusM: (cov.radii_m ?? []).includes(saved.radiusM ?? NaN)
        ? (saved.radiusM as number)
        : (cov.default_radius_m ?? 500),
      contributionShare: Math.min(Math.max(saved.contributionShare ?? 0, 0), cov.max_contribution ?? 0.5),
      kanton: saved.kanton ?? null,
      minChance: meta.gap.min_chance_options.includes(saved.minChance ?? NaN)
        ? (saved.minChance as number)
        : meta.gap.min_chance_default,
      params: { ...meta.defaults, ...keepShown(saved.params) },
      energyPrices: saved.energyPrices === "uniform" ? "uniform" : "municipal",
    });
  }, [meta, controls]);

  useEffect(() => {
    if (!controls) return;
    try {
      sessionStorage.setItem(STORE_KEY, JSON.stringify(controls));
    } catch {
      /* ignore */
    }
  }, [controls]);

  useEffect(() => {
    if (!meta) return;
    getGeometry(meta.data_version)
      .then(setGeo)
      .catch((e: Error) => setGeoError(e.message));
  }, [meta]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- on small screens start with the map
    if (!wide) setSidebarOpen(false);
  }, [wide]);

  // 300 ms after the last change: evaluate all cells on the server (the view of the chosen product)
  const debounced = useDebounced(controls, 300);
  const coverageMode = controls?.product === "coverage" && !!meta?.coverage.available;
  const covBody = useMemo(() => (debounced ? coverageBody(debounced) : null), [debounced]);
  useEffect(() => {
    if (!debounced) return;
    const ctrl = new AbortController();
    const key = JSON.stringify(debounced);
    if (debounced.product === "coverage" && covBody) {
      evaluateCoverage(covBody, ctrl.signal)
        .then((r) => setCovEvaluated({ key, cv: r }))
        .catch(() => {
          /* aborted by a newer request, or the API is down */
        });
      return () => ctrl.abort();
    }
    evaluateCells(
      {
        charger: debounced.charger,
        params: debounced.params,
        filters: {
          kanton: debounced.kanton,
          min_chance: debounced.minChance,
        },
        energy_prices: debounced.energyPrices,
      },
      ctrl.signal,
    )
      .then((r) => setEvaluated({ key, ev: r }))
      .catch(() => {
        /* aborted by a newer request, or the API is down (KPI bar keeps the last result) */
      });
    return () => ctrl.abort();
  }, [debounced, covBody]);

  // coverage plan: computed again whenever the settings change while it is shown
  const planNDebounced = useDebounced(planN, 300);
  const planKey = covBody ? JSON.stringify([covBody, planNDebounced]) : "";
  useEffect(() => {
    if (!planOn || !covBody || debounced?.product !== "coverage") return;
    const ctrl = new AbortController();
    const key = JSON.stringify([covBody, planNDebounced]);
    planCoverage({ ...covBody, n: planNDebounced }, ctrl.signal)
      .then((r) => setPlan({ key, data: r }))
      .catch(() => {
        /* aborted or the API is down */
      });
    return () => ctrl.abort();
  }, [planOn, covBody, planNDebounced, debounced?.product]);
  const planData = planOn && coverageMode ? (plan?.data ?? null) : null;
  const planRunning = planOn && plan?.key !== planKey;

  const idIndex = useMemo(() => new Map((geo?.cell_id ?? []).map((c, i) => [c, i])), [geo]);
  const marked = useMemo(
    () => (planData ? planData.picks.map((p) => idIndex.get(p.cell_id)).filter((i): i is number => i !== undefined) : []),
    [planData, idIndex],
  );
  const pickCell = useCallback(
    (id: string) => {
      const i = idIndex.get(id);
      if (i === undefined) return;
      setSelected(i);
      mapRef.current?.flyToCell(i);
    },
    [idIndex],
  );

  // deep link: /?cell=<id> selects and zooms to a cell
  useEffect(() => {
    if (!geo) return;
    const id = new URLSearchParams(window.location.search).get("cell");
    if (!id) return;
    const i = geo.cell_id.indexOf(id);
    if (i >= 0) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- one-time selection from the URL
      setSelected(i);
      setTimeout(() => mapRef.current?.flyToCell(i), 300);
    }
  }, [geo]);

  const { colors, legend, gapIndices } = useMemo(() => {
    if (!geo) return { colors: null, legend: null, gapIndices: [] as number[] };
    if (coverageMode) return { ...computeCoverageColors(covMetric, geo, cv, dark), gapIndices: [] as number[] };
    return computeColors(metric, geo, ev, dark);
  }, [geo, ev, cv, metric, covMetric, coverageMode, dark]);
  // "updating" while the controls differ from the last evaluated state (incl. the 300 ms debounce)
  const updating =
    controls !== null && JSON.stringify(controls) !== (coverageMode ? covEvaluated?.key : evaluated?.key);

  const siteHref = useCallback(
    (id: string, charger?: string) => {
      const q = [
        controls && meta ? paramsToQuery(controls.params, meta.defaults) : "",
        controls ? energyPricesToQuery(controls.energyPrices) : "",
        controls ? `min_chance=${controls.minChance}` : "",
      ]
        .filter(Boolean)
        .join("&");
      const ch = charger ?? controls?.charger ?? "dc_150";
      return `/site/?cell=${encodeURIComponent(id)}&charger=${ch}${q ? `&${q}` : ""}`;
    },
    [controls, meta],
  );

  const panelOpen = selected !== null;
  const sidebarW = 340;
  const sidebarShown = wide && sidebarOpen && meta !== null && controls !== null;
  // Switzerland is centred in the free area right of the sidebar; the map may reach under the sidebar
  const insetLeft = sidebarShown ? sidebarW + 16 : 0;
  const padding = {
    left: sidebarShown ? insetLeft + 40 : wide ? 40 : 24,
    right: wide ? 40 : 24,
    top: wide ? 130 : 110,
    bottom: 90,
  };

  if (error || geoError) return <ApiError message={error ?? geoError ?? ""} onRetry={() => (geoError ? location.reload() : reload())} />;

  return (
    <main className="fixed inset-0 overflow-hidden bg-bg">
      <h1 className="sr-only">{S.app.question}</h1>

      {/* content layer */}
      <div className="absolute inset-0" onMouseLeave={() => setHover(null)}>
        {geo && (
          <MapCanvas
            apiRef={mapRef}
            polygons={geo.polygons}
            colors={colors}
            gapIndices={gapIndices}
            showGap={!coverageMode && metric === "gap"}
            marked={marked}
            selected={selected}
            dark={dark}
            reducedMotion={reducedMotion}
            padding={padding}
            insetLeft={insetLeft}
            onHover={setHover}
            onSelect={setSelected}
          />
        )}
        {coverageMode ? (
          <CoverageTooltip hover={hover} geo={geo} cv={cv} />
        ) : (
          <CellTooltip hover={hover} geo={geo} ev={ev} />
        )}
      </div>

      {/* functional layer */}
      <div className="pointer-events-none absolute inset-0 p-3 sm:p-4">
        <AnimatePresence initial={false}>
          {meta && controls && sidebarOpen && (
            <motion.div
              key="sidebar"
              initial={{ opacity: 0, x: -30, scale: 0.98 }}
              animate={{ opacity: 1, x: 0, scale: 1 }}
              exit={{ opacity: 0, x: -30, scale: 0.98 }}
              transition={{ type: "spring", stiffness: 380, damping: 34 }}
              className="pointer-events-auto absolute bottom-3 left-3 top-3 z-20 flex w-[min(340px,calc(100vw-24px))] sm:bottom-4 sm:left-4 sm:top-4"
            >
              <Sidebar meta={meta} controls={controls} setControls={setControls}>
                <CoveragePlanSection
                  n={planN}
                  max={meta.coverage.max_plan ?? 30}
                  setN={setPlanN}
                  active={planOn}
                  onRun={() => setPlanOn(true)}
                  onClear={() => setPlanOn(false)}
                  plan={planData}
                  running={planRunning}
                  onPick={pickCell}
                />
              </Sidebar>
              {!wide && (
                <GlassButton
                  material="tinted"
                  onClick={() => setSidebarOpen(false)}
                  aria-label={S.controls.closeSidebar}
                  className="absolute -right-2 top-2 w-10 translate-x-full !px-0 bg-[var(--tooltip-bg)] text-fg"
                >
                  <X aria-hidden />
                </GlassButton>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {!sidebarOpen && (
          <GlassButton
            material="tinted"
            onClick={() => setSidebarOpen(true)}
            aria-label={S.controls.openSidebar}
            icon={<SlidersHorizontal aria-hidden />}
            iconPosition="start"
            className="pointer-events-auto absolute left-3 top-3 z-20 bg-[var(--tooltip-bg)] text-fg sm:left-4 sm:top-4"
          >
            {S.controls.heading}
          </GlassButton>
        )}

        {/* KPI bar + demo banner, centred over the free map area */}
        <div
          className="absolute top-3 z-10 flex flex-col items-center gap-2 sm:top-4"
          style={{ left: wide ? sidebarW + 32 : 12, right: wide && panelOpen ? 372 : 12 }}
        >
          <div className={`pointer-events-auto ${wide ? "" : "mt-14"}`}>
            {coverageMode ? <CoverageKpiBar cv={cv} updating={updating} /> : <KpiBar ev={ev} updating={updating} />}
          </div>
          <DemoBanner meta={meta} className="pointer-events-auto max-w-[640px]" />
        </div>

        {/* detail panel */}
        <div className="pointer-events-none absolute bottom-4 right-4 top-4 z-30 flex items-start">
          {coverageMode ? (
            <CoverageDetailPanel
              index={selected}
              geo={geo}
              body={covBody}
              selectedSolution={controls?.solution ?? "ac_22"}
              minUnserved={meta?.coverage.min_unserved ?? 10}
              siteHref={siteHref}
              onClose={() => setSelected(null)}
            />
          ) : (
            <DetailPanel
              index={selected}
              geo={geo}
              ev={ev}
              charger={controls?.charger ?? "dc_150"}
              siteHref={siteHref}
              onClose={() => setSelected(null)}
            />
          )}
        </div>

        {/* metric switcher (bottom centre, above the basemap attribution) */}
        <div
          className="absolute bottom-14 z-10 flex justify-center"
          style={{ left: sidebarShown ? sidebarW + 32 : 12, right: wide && panelOpen ? 372 : 12 }}
        >
          <div className="scrollbar-none pointer-events-auto w-full max-w-[680px] overflow-x-auto rounded-full">
            {coverageMode ? (
              <SegmentedControl
                label={S.controls.metric}
                variant="clear"
                size={wide && panelOpen ? "sm" : "md"}
                value={covMetric}
                onChange={setCovMetric}
                options={COVERAGE_METRICS.map((m) => ({
                  value: m,
                  label: S.coverage.metrics[m],
                  title: S.coverage.metricsLong[m],
                }))}
              />
            ) : (
              <SegmentedControl
                label={S.controls.metric}
                variant="clear"
                size={wide && panelOpen ? "sm" : "md"}
                value={metric}
                onChange={setMetric}
                options={METRIC_ORDER.map((m) => ({ value: m, label: S.metrics[m], title: S.metricsLong[m] }))}
              />
            )}
          </div>
        </div>

        {/* zoom + legend (right) */}
        <div
          className="absolute bottom-32 z-10 flex flex-col items-end gap-2"
          style={{ right: panelOpen && wide ? 372 : 16 }}
        >
          <div className="pointer-events-auto">
            <ZoomControls onZoom={(d) => mapRef.current?.zoomBy(d)} onReset={() => mapRef.current?.fitSwitzerland()} />
          </div>
          <div className="pointer-events-auto">
            <LegendChips
              legend={legend}
              title={coverageMode ? S.coverage.metricsLong[covMetric] : S.metricsLong[metric]}
              planned={marked.length > 0}
            />
          </div>
        </div>
      </div>
    </main>
  );
}
