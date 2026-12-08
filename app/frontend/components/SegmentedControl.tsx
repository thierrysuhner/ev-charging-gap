"use client";

import { GlassTabs } from "@/components/liquid-glass";

interface Option<T extends string> {
  value: T;
  label: string;
  title?: string;
}

/**
 * Segmented control: GlassTabs from Liquid Glass UI (the selection travels as a glass lens; one tab stop,
 * arrow keys, reduced motion handled by the kit).
 * variant "clear": straight on the map, on a clear-glass backing of our own so the labels stay readable over any map
 * colour; the selection is a soft accent pill.
 * variant "inset": inside a panel, as wide as the panel.
 * The labels take the app's text colours (≥ 4.5:1); the selected one takes the unselected colour while the lens is
 * away from it, as the kit's docs describe. The selected label stays dark in the light theme (light in the dark one):
 * while the lens travels the kit draws labels in their own colour wherever the selected one would not read on the
 * track, so a white label on a solid accent pill showed dark for about a second before it turned white.
 */
export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  label,
  variant = "inset",
  size = "md",
}: {
  options: Option<T>[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  variant?: "clear" | "inset";
  size?: "sm" | "md";
}) {
  const clear = variant === "clear";
  const tabs = (
    <GlassTabs
      aria-label={label}
      size={size}
      value={value}
      onValueChange={onChange}
      highlightClassName={`${clear ? "bg-[var(--accent-soft)]" : "bg-[var(--surface)]"} ring-1 ring-accent/60`}
      className="w-full [&>button]:flex-1"
      options={options.map((o) => ({
        value: o.value,
        label: (
          <span
            title={o.title}
            className={o.value === value ? "text-fg [[data-glass-traveling]_&]:text-fg-2" : "text-fg-2"}
          >
            {o.label}
          </span>
        ),
      }))}
    />
  );
  // on the map: a plain backing of our own (the kit clears the background of its own host)
  return clear ? <div className="glass-clear w-max min-w-full rounded-full">{tabs}</div> : tabs;
}
