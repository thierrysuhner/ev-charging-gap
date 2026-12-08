"use client";

import { useId } from "react";
import { RangeSlider } from "@/components/liquid-glass/controls/RangeSlider";
import { usePrefs } from "@/lib/prefs";

/** Decimals of a step (0.01 → 2), to round away floating-point noise such as 0.07000000000000001. */
function decimals(step: number): number {
  const s = String(step);
  return s.includes(".") ? s.length - s.indexOf(".") - 1 : 0;
}

/**
 * Range slider: RangeSlider from Liquid Glass UI (a white pill that opens into a glass lens while held; keyboard,
 * label and screen readers from the kit). The formatted value (CHF, %, years) shows on the label row and is what screen
 * readers announce; the help text describes the slider. The filled track is the accent colour of the theme.
 */
export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  help,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format: (v: number) => string;
  help?: string;
}) {
  const { dark } = usePrefs();
  const id = useId();
  const places = decimals(step);
  return (
    <div>
      <RangeSlider
        label={label}
        value={value}
        min={min}
        max={max}
        step={step}
        size="sm"
        format={format}
        describedBy={help ? `${id}-help` : undefined}
        color={dark ? "#12c2a8" : "#0b8f7c"}
        onChange={(v) => onChange(Number(v.toFixed(places)))}
      />
      {help && (
        <p id={`${id}-help`} className="mt-1 text-xs text-fg-2">
          {help}
        </p>
      )}
    </div>
  );
}
