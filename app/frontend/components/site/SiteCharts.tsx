"use client";

/** Chart for the site page. Content layer: calm matte surfaces, no glass. */
import type { BusinessCharger } from "@/lib/api";
import { fmtPct } from "@/lib/format";
import { S } from "@/lib/strings";

/** Occupancy per charger: band = uncertainty, dot = prediction, dashed line = break-even. */
export function OccupancyChart({ rows }: { rows: BusinessCharger[] }) {
  const vals = rows.flatMap((r) => [r.occupancy_high ?? 0, r.break_even_occupancy ?? 0, r.occupancy ?? 0]);
  const top = Math.min(1, Math.max(0.1, Math.ceil((Math.max(...vals.filter(Number.isFinite)) * 1.15) / 0.05) * 0.05));
  const ticks = Array.from({ length: 6 }, (_, i) => (top * i) / 5);
  const x = (v: number | null | undefined) => `${Math.min(100, Math.max(0, ((v ?? 0) / top) * 100))}%`;
  return (
    <figure>
      <div className="space-y-4" role="list">
        {rows.map((r) => (
          <div key={r.charger} role="listitem" className="grid grid-cols-[72px_1fr_64px] items-center gap-3">
            <span className="text-[13px] font-semibold">{S.chargersShort[r.charger]}</span>
            <div className="relative h-7">
              <div className="absolute inset-x-0 top-1/2 h-px bg-[var(--hairline)]" />
              {r.available && (
                <>
                  <div
                    className="absolute top-1/2 h-3 -translate-y-1/2 rounded-full bg-accent/30"
                    style={{ left: x(r.occupancy_low), width: `calc(${x(r.occupancy_high)} - ${x(r.occupancy_low)})` }}
                    title={`${S.site.uncertainty}: ${fmtPct(r.occupancy_low, 1)} – ${fmtPct(r.occupancy_high, 1)}`}
                  />
                  <div
                    className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--surface)] bg-accent shadow"
                    style={{ left: x(r.occupancy) }}
                    title={`${S.site.prediction}: ${fmtPct(r.occupancy, 1)}`}
                  />
                  {Number.isFinite(r.break_even_occupancy ?? NaN) && (r.break_even_occupancy ?? 2) <= top && (
                    <div
                      className="absolute top-0 h-7 border-l-2 border-dashed border-fg"
                      style={{ left: x(r.break_even_occupancy) }}
                      title={`${S.site.breakEven}: ${fmtPct(r.break_even_occupancy, 1)}`}
                    />
                  )}
                </>
              )}
            </div>
            <span className="tabular text-right text-[13px] font-medium">{fmtPct(r.occupancy, 1)}</span>
          </div>
        ))}
      </div>
      <div className="mt-2 grid grid-cols-[72px_1fr_64px] gap-3">
        <span />
        <div className="relative h-4 text-[11px] text-fg-2">
          {ticks.map((t) => (
            <span key={t} className="tabular absolute -translate-x-1/2 whitespace-nowrap" style={{ left: x(t) }}>
              {fmtPct(t)}
            </span>
          ))}
        </div>
      </div>
      <figcaption className="mt-3 flex flex-wrap gap-4 text-[12px] text-fg-2">
        <span className="flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-full bg-accent" aria-hidden /> {S.site.prediction}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-6 rounded-full bg-accent/30" aria-hidden /> {S.site.uncertainty}
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-3 border-l-2 border-dashed border-fg" aria-hidden /> {S.site.breakEven}
        </span>
      </figcaption>
    </figure>
  );
}
