"use client";

import { ArrowDown, ArrowUp, Download } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { GlassButton } from "@/components/liquid-glass";
import { Switch } from "@/components/liquid-glass/controls/Switch";
import { GlassSelect } from "@/components/liquid-glass/glass-select";
import { getRanking, rankingUrl, type ChargerKey, type RankingQuery, type RankingRow, type RankingSort } from "@/lib/api";
import { fmtChf, fmtInt, fmt1, fmtPct } from "@/lib/format";
import { useDebounced, useMeta } from "@/lib/hooks";
import { usePrefs } from "@/lib/prefs";
import { S } from "@/lib/strings";
import { ApiError, PageHeader } from "./Chrome";
import { PlanView } from "./PlanView";
import { SegmentedControl } from "./SegmentedControl";

type Col = keyof RankingRow;
const COLS: { key: Col; num: boolean; fmt: (r: RankingRow) => string }[] = [
  { key: "rank", num: true, fmt: (r) => String(r.rank) },
  { key: "gemeinde", num: false, fmt: (r) => r.gemeinde },
  { key: "kanton", num: false, fmt: (r) => r.kanton },
  { key: "pop", num: true, fmt: (r) => fmtInt(r.pop) },
  { key: "cp_total_3x3", num: true, fmt: (r) => fmtInt(r.cp_total_3x3) },
  { key: "nearest_same_kind_km", num: true, fmt: (r) => (r.nearest_same_kind_km === null ? "–" : `${fmt1(r.nearest_same_kind_km)} km`) },
  { key: "pred_occupancy", num: true, fmt: (r) => fmtPct(r.pred_occupancy, 1) },
  { key: "break_even_chance", num: true, fmt: (r) => fmtPct(r.break_even_chance) },
  { key: "npv_chf", num: true, fmt: (r) => fmtChf(r.npv_chf) },
  { key: "gap", num: false, fmt: (r) => (r.gap ? S.tooltip.yes : S.tooltip.no) },
];
const CHARGERS: ChargerKey[] = ["ac_22", "dc_50", "dc_150", "dc_350"];
const PLAN_SIZES = [3, 5, 10, 15];
const LIMITS = [50, 200, 500, 2000];
const SORTS: RankingSort[] = ["gap", "npv", "chance"];
const SORT_LABELS: Record<RankingSort, string> = { gap: S.ranking.sortGap, npv: S.ranking.sortNpv, chance: S.ranking.sortChance };
/** Value of "all cantons" in the select (the kit's select keeps null for "nothing chosen"). */
const ALL = "all";
type Mode = "ranking" | "plan";
const field = "h-10 rounded-full border border-[var(--hairline)] bg-[var(--surface)] px-4 text-sm text-fg";

export default function RankingTable() {
  const { meta, error, reload } = useMeta();
  const { dark } = usePrefs();
  const router = useRouter();
  const [q, setQ] = useState<RankingQuery>({
    charger: "ac_22",
    sort: "gap",
    kanton: null,
    min_chance: null,
    gap_only: false,
    limit: 200,
  });
  const [mode, setMode] = useState<Mode>("ranking");
  const [planN, setPlanN] = useState(5);
  const [spacing, setSpacing] = useState(0);
  const plan = mode === "plan" && !!meta;
  const dq = useDebounced(q, 300);
  const [rows, setRows] = useState<RankingRow[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: Col; asc: boolean } | null>(null);

  useEffect(() => {
    let alive = true;
    getRanking(dq)
      .then((r) => {
        if (alive) {
          setRows(r.rows);
          setFailed(null);
        }
      })
      .catch((e: Error) => alive && setFailed(e.message));
    return () => {
      alive = false;
    };
  }, [dq]);

  const sorted = useMemo(() => {
    if (!rows || !sort) return rows;
    const dir = sort.asc ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = a[sort.key];
      const y = b[sort.key];
      if (x === y) return 0;
      if (x === null) return 1;
      if (y === null) return -1;
      return (x > y ? 1 : -1) * dir;
    });
  }, [rows, sort]);

  if (error) return <ApiError message={error} onRetry={reload} />;
  const set = <K extends keyof RankingQuery>(k: K, v: RankingQuery[K]) => setQ({ ...q, [k]: v });
  const toggleSort = (key: Col) =>
    setSort((s) => (s?.key === key ? { key, asc: !s.asc } : { key, asc: key === "gemeinde" || key === "kanton" || key === "rank" }));

  return (
    <div className="min-h-screen pb-16">
      <PageHeader meta={meta} />
      <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">{S.ranking.title}</h1>
        <p className="mt-1 text-fg-2">{S.ranking.intro}</p>

        {meta && (
          <div className="mt-5 w-full max-w-xs">
            <SegmentedControl
              label={S.ranking.mode}
              size="sm"
              value={mode}
              onChange={setMode}
              options={[
                { value: "ranking", label: S.ranking.modeRanking },
                { value: "plan", label: S.ranking.modePlan },
              ]}
            />
          </div>
        )}

        <div className="surface mt-4 flex flex-wrap items-end gap-4 p-4">
          <div className="w-full max-w-sm">
            <div className="mb-1.5 text-[13px] font-medium">{S.controls.charger}</div>
            <SegmentedControl
              label={S.controls.charger}
              size="sm"
              value={q.charger}
              onChange={(v) => set("charger", v)}
              options={CHARGERS.map((c) => ({ value: c, label: S.chargersShort[c] }))}
            />
          </div>
          {!plan && <div>
            <div className="mb-1.5 text-[13px] font-medium">{S.ranking.sortBy}</div>
            <SegmentedControl
              label={S.ranking.sortBy}
              size="sm"
              value={q.sort}
              onChange={(v) => set("sort", v)}
              options={SORTS.map((v) => ({ value: v, label: SORT_LABELS[v] }))}
            />
          </div>}
          <GlassSelect
            label={S.controls.kanton}
            size="md"
            tempo="quick"
            className="w-52"
            value={q.kanton ?? ALL}
            onValueChange={(v) => set("kanton", v && v !== ALL ? v : null)}
            options={[{ value: ALL, label: S.controls.allKantone }, ...(meta?.kantone ?? []).map((k) => ({ value: k, label: k }))]}
          />
          {meta && (
            <div>
              <div className="mb-1.5 text-[13px] font-medium">{S.controls.minChance}</div>
              <SegmentedControl
                label={S.controls.minChance}
                size="sm"
                value={String(q.min_chance ?? meta.gap.min_chance_default)}
                onChange={(v) => set("min_chance", Number(v))}
                options={meta.gap.min_chance_options.map((o) => ({ value: String(o), label: `${Math.round(o * 100)} %` }))}
              />
            </div>
          )}
          {plan ? (
            <>
              <div>
                <div className="mb-1.5 text-[13px] font-medium">{S.plan.sites}</div>
                <SegmentedControl
                  label={S.plan.sites}
                  size="sm"
                  value={String(planN)}
                  onChange={(v) => setPlanN(Number(v))}
                  options={PLAN_SIZES.map((n) => ({ value: String(n), label: String(n) }))}
                />
              </div>
              <div>
                <label htmlFor="r-spacing" className="mb-1.5 block text-[13px] font-medium">{S.plan.spacing}</label>
                <input id="r-spacing" type="number" min={0} max={meta?.gap.max_distance_km ?? 20} step={0.5} className={`tabular w-24 ${field}`}
                  value={spacing} aria-describedby="r-spacing-note"
                  onChange={(e) => setSpacing(Math.min(meta?.gap.max_distance_km ?? 20, Math.max(0, Number(e.target.value) || 0)))} />
              </div>
              <p id="r-spacing-note" className="w-full text-[12px] text-fg-2">{S.plan.spacingNote}</p>
            </>
          ) : (<>
          <div>
            <div className="mb-1.5 text-[13px] font-medium">{S.ranking.limit}</div>
            <SegmentedControl
              label={S.ranking.limit}
              size="sm"
              value={String(q.limit)}
              onChange={(v) => set("limit", Number(v))}
              options={LIMITS.map((n) => ({ value: String(n), label: fmtInt(n) }))}
            />
          </div>
          <div className="flex h-9 items-center">
            <Switch label={S.ranking.gapOnly} size="sm" color={dark ? "#12c2a8" : "#0b8f7c"} checked={q.gap_only} onChange={(v) => set("gap_only", v)} />
          </div>
          <GlassButton
            asChild
            material="tinted"
            icon={<Download aria-hidden />}
            iconPosition="start"
            className="ml-auto bg-accent-ink text-on-accent"
          >
            <a href={rankingUrl(q, "csv")}>{S.ranking.download}</a>
          </GlassButton>
          </>)}
        </div>

        {plan && (
          <PlanView
            query={{ charger: q.charger, kanton: q.kanton, min_chance: q.min_chance, n: planN, min_spacing_km: spacing }}
          />
        )}

        {!plan && failed && <p className="surface mt-4 p-4 text-fg-2">{failed}</p>}

        {!plan && <div className="surface mt-4 overflow-x-auto">
          <table className="tabular w-full min-w-[760px] text-[14px]">
            <caption className="sr-only">
              {S.ranking.title}. {S.ranking.sortHint}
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
                        onClick={() => toggleSort(c.key)}
                        className={`inline-flex items-center gap-1 rounded-full px-1 hover:text-fg ${active ? "text-fg" : ""}`}
                      >
                        {S.ranking.columns[c.key]}
                        {active && (sort.asc ? <ArrowUp size={13} aria-hidden /> : <ArrowDown size={13} aria-hidden />)}
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {sorted?.map((r) => (
                <tr
                  key={r.cell_id}
                  tabIndex={0}
                  onClick={() => router.push(`/site/?cell=${r.cell_id}&charger=${q.charger}`)}
                  onKeyDown={(e) => e.key === "Enter" && router.push(`/site/?cell=${r.cell_id}&charger=${q.charger}`)}
                  className="cursor-pointer border-b border-[var(--hairline)] hover:bg-[var(--surface-2)]"
                >
                  {COLS.map((c) => (
                    <td
                      key={c.key}
                      className={`px-3 py-2 ${c.num ? "text-right" : ""} ${c.key === "gemeinde" ? "font-medium" : ""} ${
                        c.key === "npv_chf" ? ((r.npv_chf ?? 0) >= 0 ? "text-[#1f6aa5] dark:text-[#6aaee0]" : "text-[#b44d00] dark:text-[#f08a3e]") : ""
                      }`}
                    >
                      {c.key === "gap" && r.gap ? (
                        <span className="rounded-full bg-gap px-2 py-0.5 text-[12px] font-semibold text-[#0e1726]">{S.legend.gap}</span>
                      ) : (
                        c.fmt(r)
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {sorted && sorted.length === 0 && <p className="p-6 text-center text-fg-2">{S.ranking.empty}</p>}
          {!sorted && !failed && <p className="p-6 text-center text-fg-2">{S.app.loading}</p>}
        </div>}
      </main>
    </div>
  );
}
