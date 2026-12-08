"use client";

import { CheckCircle2, ExternalLink, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { getSources, type Sources } from "@/lib/api";
import { fmtInt } from "@/lib/format";
import { useMeta } from "@/lib/hooks";
import { S } from "@/lib/strings";
import { ApiError, PageHeader } from "./Chrome";

function Badge({ ok, children }: { ok: boolean; children: React.ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[12px] font-semibold ${
        ok ? "bg-success/15 text-accent-ink" : "bg-warn text-[#0e1726]"
      }`}
    >
      {ok ? <CheckCircle2 size={13} aria-hidden /> : <TriangleAlert size={13} aria-hidden />}
      {children}
    </span>
  );
}

/** Key figures as large numbers with a short explanation, side by side on wider screens. */
function FactGrid({ facts }: { facts: readonly { value: string; text: string }[] }) {
  return (
    <ul className="mt-4 grid gap-3 sm:grid-cols-3">
      {facts.map((f) => (
        <li key={f.value} className="rounded-2xl bg-[var(--surface-2)] p-4">
          <div className="tabular text-3xl font-semibold tracking-tight">{f.value}</div>
          <p className="mt-1 text-[14px] leading-snug">{f.text}</p>
        </li>
      ))}
    </ul>
  );
}

export default function MethodPage() {
  const { meta, error, reload } = useMeta();
  const [src, setSrc] = useState<Sources | null>(null);
  useEffect(() => {
    getSources().then(setSrc).catch(() => setSrc(null));
  }, []);
  if (error) return <ApiError message={error} onRetry={reload} />;
  const problems = meta?.schema.filter((r) => !r.ok) ?? [];
  // technical details only when something is not real (the demo banner links here)
  const attention =
    !!meta && (problems.length > 0 || meta.data.cells.kind !== "real" || meta.data.predictions.kind !== "real" || meta.business.kind !== "real");

  return (
    <div className="min-h-screen pb-16">
      <PageHeader meta={meta} />
      <main className="mx-auto max-w-4xl px-4 pt-6 sm:px-6">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">{S.method.title}</h1>
        <p className="mt-2 text-lg text-fg-2">{S.app.question}</p>
        <p className="mt-2 text-fg-2">{S.method.intro}</p>

        <section className="surface mt-8 p-6">
          <h2 className="mb-4 text-xl font-semibold tracking-tight">{S.method.approach}</h2>
          <ol className="space-y-4">
            {S.method.steps.map((step, i) => (
              <li key={step.title} className="flex gap-3">
                <span
                  aria-hidden
                  className="tabular mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[var(--surface-2)] text-[13px] font-semibold"
                >
                  {i + 1}
                </span>
                <div>
                  <h3 className="font-semibold">{step.title}</h3>
                  <p className="mt-0.5 leading-relaxed">{step.text}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>

        <section className="surface mt-6 p-6">
          <h2 className="mb-2 text-xl font-semibold tracking-tight">{S.method.reliability}</h2>
          <p className="leading-relaxed">{S.method.reliabilityIntro}</p>
          <FactGrid facts={S.method.facts} />
        </section>

        <section className="surface mt-6 p-6">
          <h2 className="mb-3 text-xl font-semibold tracking-tight">{S.method.limitations}</h2>
          <ul className="list-disc space-y-1.5 pl-5 leading-relaxed">
            {S.method.limitationsList.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </section>

        <section className="surface mt-6 p-6">
          <h2 className="mb-4 text-xl font-semibold tracking-tight">{S.method.sources}</h2>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-[13px]">
              <thead>
                <tr className="border-b border-[var(--hairline)] text-left text-[12px] text-fg-2">
                  <th scope="col" className="py-2 pr-2 font-medium">#</th>
                  <th scope="col" className="py-2 pr-3 font-medium">{S.method.dataset}</th>
                  <th scope="col" className="py-2 pr-3 font-medium">{S.method.use}</th>
                  <th scope="col" className="py-2 font-medium">{S.method.terms}</th>
                </tr>
              </thead>
              <tbody>
                {src?.sources.map((s) => (
                  <tr key={s.id} className="border-b border-[var(--hairline)] align-top">
                    <td className="tabular py-2 pr-2 text-fg-2">{s.id}</td>
                    <td className="py-2 pr-3">
                      <div className="font-medium">{s.dataset}</div>
                      <div className="mt-0.5 flex flex-wrap gap-x-3">
                        {s.links.map((l) => (
                          <a
                            key={l.url}
                            href={l.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-0.5 text-[12px] font-medium text-accent-ink underline-offset-2 hover:underline"
                          >
                            {l.label}
                            <ExternalLink size={11} aria-hidden />
                          </a>
                        ))}
                      </div>
                    </td>
                    <td className="py-2 pr-3 text-fg-2">{s.use}</td>
                    <td className="py-2 text-fg-2">{s.terms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {src?.licence_note && <p className="mt-4 text-[13px] text-fg-2">{src.licence_note}</p>}
          <h3 className="mb-2 mt-5 text-[14px] font-semibold">{S.method.attributions}</h3>
          <ul className="flex flex-wrap gap-2">
            {src?.attributions.map((a) => (
              <li key={a} className="rounded-full bg-[var(--surface-2)] px-3 py-1 text-[12px]">
                {a}
              </li>
            ))}
          </ul>
        </section>

        {attention && (
          <details id="status" open className="surface mt-6 scroll-mt-28 p-6">
            <summary className="cursor-pointer rounded-lg text-xl font-semibold tracking-tight">{S.method.status}</summary>
            <div className="mt-4">
              {meta && (
                <dl className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <dt className="text-[13px] text-fg-2">{S.method.cells}</dt>
                    <dd className="mt-0.5 flex flex-wrap items-center gap-2">
                      <Badge ok={meta.data.cells.kind === "real"}>{meta.data.cells.kind === "real" ? S.method.real : S.method.mock}</Badge>
                      <span className="tabular text-[13px]">{fmtInt(meta.data.cells.rows)} cells</span>
                    </dd>
                    <dd className="mt-1 break-all font-mono text-[11px] text-fg-2">{meta.data.cells.path}</dd>
                  </div>
                  <div>
                    <dt className="text-[13px] text-fg-2">{S.method.predictions}</dt>
                    <dd className="mt-0.5 flex flex-wrap items-center gap-2">
                      <Badge ok={meta.data.predictions.kind === "real"}>
                        {meta.data.predictions.kind === "real" ? S.method.real : S.method.mock}
                      </Badge>
                      <span className="text-[13px]">
                        {S.method.model}: {meta.model_version}
                      </span>
                    </dd>
                    <dd className="mt-1 break-all font-mono text-[11px] text-fg-2">{meta.data.predictions.path}</dd>
                  </div>
                  <div>
                    <dt className="text-[13px] text-fg-2">{S.method.business}</dt>
                    <dd className="mt-0.5">
                      <Badge ok={meta.business.kind === "real"}>
                        {meta.business.kind === "real" ? S.method.realModule : S.method.stub}
                      </Badge>
                    </dd>
                    <dd className="mt-1 break-all font-mono text-[11px] text-fg-2">{meta.business.path}</dd>
                  </div>
                </dl>
              )}
              {meta && problems.length === 0 && meta.data.cells.kind === "real" && (
                <p className="mt-4 text-[13px] text-fg-2">{S.method.schemaOk}</p>
              )}
              {problems.length > 0 && (
                <div className="mt-5">
                  <h3 className="mb-2 text-[14px] font-semibold">{S.method.schemaIssues}</h3>
                  <ul className="space-y-2 text-[13px]">
                    {problems.map((p) => (
                      <li key={p.file + (p.warning ?? "")} className="rounded-xl bg-[var(--surface-2)] p-3">
                        <div className="break-all font-mono text-[12px]">{p.file}</div>
                        {p.error && <div>{p.error}</div>}
                        {p.warning && <div>{p.warning}</div>}
                        {p.missing.length > 0 && (
                          <div>
                            {S.method.missing}: {p.missing.join(", ")}
                          </div>
                        )}
                        {Object.keys(p.renamed).length > 0 && (
                          <div>
                            {S.method.renamed}:{" "}
                            {Object.entries(p.renamed)
                              .map(([a, b]) => `${b} → ${a}`)
                              .join(", ")}
                          </div>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </details>
        )}
      </main>
    </div>
  );
}
