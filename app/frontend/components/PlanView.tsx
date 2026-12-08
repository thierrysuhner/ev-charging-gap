"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { planSites, type ChargerKey, type PlanResult, type PlanSite } from "@/lib/api";
import { fmtChf, fmtPct } from "@/lib/format";
import { useDebounced } from "@/lib/hooks";
import { S } from "@/lib/strings";

export interface PlanQuery {
  charger: ChargerKey;
  kanton: string | null;
  min_chance: number | null;
  n: number;
  min_spacing_km: number;
}

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="surface px-4 py-3">
      <div className="text-[12px] font-medium text-fg-2">{label}</div>
      <div className="tabular mt-0.5 text-2xl font-semibold tracking-tight">{value}</div>
      {sub && <div className="text-[12px] text-fg-2">{sub}</div>}
    </div>
  );
}

/** "a → b" when the plan changes a value, else just a. */
function Change({ alone, together, fmt }: { alone: number | null; together: number | null; fmt: (v: number | null) => string }) {
  const changed = alone !== null && together !== null && Math.abs(together - alone) > 1e-9;
  if (!changed) return <>{fmt(together ?? alone)}</>;
  return (
    <span title={`${fmt(alone)} ${S.plan.alone}, ${fmt(together)} ${S.plan.together}`}>
      <span className="text-fg-2 line-through decoration-1">{fmt(alone)}</span> {fmt(together)}
    </span>
  );
}

const npvClass = (v: number | null) => ((v ?? 0) >= 0 ? "text-[#1f6aa5] dark:text-[#6aaee0]" : "text-[#b44d00] dark:text-[#f08a3e]");
const pct = (v: number | null) => fmtPct(v, 1);
const chf = (v: number | null) => fmtChf(v);

function Table({ rows, first, charger }: { rows: (PlanSite & { key: number })[]; first: string; charger: ChargerKey }) {
  const router = useRouter();
  const C = S.plan.columns;
  const open = (cell: string) => router.push(`/site/?cell=${cell}&charger=${charger}`);
  return (
    <div className="surface mt-3 overflow-x-auto">
      <table className="tabular w-full min-w-[720px] text-[14px]">
        <thead>
          <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
            <th scope="col" className="px-3 py-3 font-semibold">{first}</th>
            <th scope="col" className="px-3 py-3 font-semibold">{C.gemeinde}</th>
            <th scope="col" className="px-3 py-3 font-semibold">{C.kanton}</th>
            <th scope="col" className="px-3 py-3 text-right font-semibold">{C.occupancy}</th>
            <th scope="col" className="px-3 py-3 text-right font-semibold">{C.chance}</th>
            <th scope="col" className="px-3 py-3 text-right font-semibold">{C.npv}</th>
            <th scope="col" className="px-3 py-3 text-right font-semibold">{C.competes}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.cell_id}
              tabIndex={0}
              onClick={() => open(r.cell_id)}
              onKeyDown={(e) => e.key === "Enter" && open(r.cell_id)}
              className="cursor-pointer border-b border-[var(--hairline)] hover:bg-[var(--surface-2)]"
            >
              <td className="px-3 py-2">{r.key}</td>
              <td className="px-3 py-2 font-medium">{r.gemeinde}</td>
              <td className="px-3 py-2">{r.kanton}</td>
              <td className="px-3 py-2 text-right">
                <Change alone={r.occupancy_alone} together={r.occupancy} fmt={pct} />
              </td>
              <td className="px-3 py-2 text-right">
                <Change alone={r.chance_alone} together={r.chance} fmt={(v) => fmtPct(v)} />
              </td>
              <td className={`px-3 py-2 text-right ${npvClass(r.npv)}`}>
                <Change alone={r.npv_alone} together={r.npv} fmt={chf} />
              </td>
              <td className="px-3 py-2 text-right">{r.competes_with.length ? r.competes_with.map((k) => `#${k}`).join(", ") : S.plan.noCompetition}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PlanView({ query }: { query: PlanQuery }) {
  const dq = useDebounced(query, 400);
  const [result, setResult] = useState<{ key: string; plan: PlanResult } | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const key = JSON.stringify(dq);

  useEffect(() => {
    const ctl = new AbortController();
    planSites(
      {
        charger: dq.charger,
        n: dq.n,
        min_spacing_km: dq.min_spacing_km,
        filters: {
          kanton: dq.kanton,
          ...(dq.min_chance !== null ? { min_chance: dq.min_chance } : {}),
        },
      },
      ctl.signal,
    )
      .then((plan) => {
        setResult({ key, plan });
        setFailed(null);
      })
      .catch((e: Error) => e.name !== "AbortError" && setFailed(e.message));
    return () => ctl.abort();
  }, [dq, key]);

  const plan = result?.plan ?? null;
  const busy = !failed && result?.key !== JSON.stringify(query);
  const s = plan?.summary;

  return (
    <section aria-labelledby="plan-heading" aria-busy={busy} className="mt-4">
      <h2 id="plan-heading" className="sr-only">{S.ranking.modePlan}</h2>
      <p className="max-w-3xl text-[14px] text-fg-2">{S.plan.intro}</p>
      {failed && <p className="surface mt-4 p-4 text-fg-2">{failed}</p>}
      {!plan && !failed && <p className="surface mt-4 p-6 text-center text-fg-2">{S.plan.running}</p>}
      {plan && s && (
        <div className={busy ? "opacity-60 transition-opacity" : "transition-opacity"}>
          <div className="mt-4 grid gap-3 sm:grid-cols-3">
            <Kpi label={S.plan.kpiPlanned} value={String(s.planned)} sub={S.plan.kpiPlannedOf(plan.n)} />
            <Kpi label={S.plan.kpiNpv} value={fmtChf(s.npv)} sub={S.plan.kpiNpvNote} />
            <Kpi
              label={S.plan.kpiRanking}
              value={fmtChf(s.ranking_npv)}
              sub={S.plan.kpiRankingNote(fmtChf(s.ranking_npv_alone), s.ranking_close_pairs)}
            />
          </div>
          {s.planned === 0 ? (
            <p className="surface mt-4 p-6 text-center text-fg-2">{S.plan.none}</p>
          ) : (
            <>
              {s.planned < plan.n && <p className="mt-3 text-[13px] text-fg-2">{S.plan.fewer(s.planned)}</p>}
              <Table rows={plan.picks.map((p) => ({ ...p, key: p.order }))} first={S.plan.columns.order} charger={plan.charger} />
            </>
          )}
          {plan.ranking_top.length > 0 && (
            <>
              <h3 className="mt-8 text-lg font-semibold tracking-tight">{S.plan.rankingHeading}</h3>
              <p className="mt-1 text-[13px] text-fg-2">{S.plan.rankingNote}</p>
              <Table rows={plan.ranking_top.map((p) => ({ ...p, key: p.rank }))} first={S.plan.columns.order} charger={plan.charger} />
            </>
          )}
          <p className="mt-4 max-w-3xl text-[12px] text-fg-2">
            {S.plan.method(fmtPct(plan.competition.loss), plan.competition.radius_km, plan.competition.kind)}
          </p>
        </div>
      )}
    </section>
  );
}
