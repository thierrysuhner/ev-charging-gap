import type { ParamSpec } from "./api";

/**
 * Business-case assumptions offered as sliders. The others (lifetime, ramp-up, subsidy per point) keep their
 * defaults from scripts/business_case.py; the site page shows them as tipping points.
 */
export const SHOWN_PARAMS = ["energy_price_chf_kwh", "occupancy_growth", "discount_rate"];

export const shownParams = (params: ParamSpec[]): ParamSpec[] => params.filter((p) => SHOWN_PARAMS.includes(p.key));

/** Only the shown sliders: a value saved before a slider was hidden must not apply unseen. */
export function keepShown(params: Record<string, number> | undefined): Record<string, number> {
  return Object.fromEntries(Object.entries(params ?? {}).filter(([k]) => SHOWN_PARAMS.includes(k)));
}
