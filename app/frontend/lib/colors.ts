/** Colour scales for the map (Alpine Volt). All return [r, g, b, a] with 0–255. */

export type RGBA = [number, number, number, number];

const hex = (h: string): [number, number, number] => {
  const v = h.replace("#", "");
  return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
};

// Perceptually uniform, colour-blind safe, no rainbow
export const VIRIDIS = ["#440154", "#482878", "#3e4a89", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6dcd59", "#b4de2c", "#fde725"].map(hex);
export const MAKO = ["#0b0405", "#2e1e3b", "#413d7b", "#37659e", "#348fa7", "#40b7ad", "#8ad9b1", "#def5e5"].map(hex);

export const GAP: RGBA = [255, 176, 32, 235];
/** Funding stages of the coverage view: pays off (blue), with contribution (amber), needs support (orange). */
export const STAGE_COLORS: RGBA[] = [
  [44, 123, 182, 215],
  [255, 176, 32, 225],
  [230, 97, 1, 215],
];
export const STAGE_CSS = ["#2c7bb6", "#ffb020", "#e66101"];
export const NPV_NEG = hex("#e66101");
export const NPV_POS = hex("#2c7bb6");
const NPV_MID_LIGHT = hex("#eef1f5");
const NPV_MID_DARK = hex("#2a3242");

function ramp(stops: [number, number, number][], t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function sequential(t: number, scale: "viridis" | "mako", dark: boolean, alpha = 200): RGBA {
  // mako runs light->dark in light mode and dark->light in dark mode, so low values recede in both
  const stops = scale === "viridis" ? VIRIDIS : dark ? MAKO.slice(1) : [...MAKO].reverse().slice(0, -1);
  const [r, g, b] = ramp(stops, t);
  return [r, g, b, alpha];
}

export function diverging(t: number, dark: boolean, alpha = 210): RGBA {
  // t in [-1, 1]: orange (negative) -> neutral -> blue (positive)
  const mid = dark ? NPV_MID_DARK : NPV_MID_LIGHT;
  const c = t < 0 ? ramp([mid, NPV_NEG], -t) : ramp([mid, NPV_POS], t);
  return [c[0], c[1], c[2], alpha];
}

export function muted(dark: boolean): RGBA {
  return dark ? [154, 166, 184, 34] : [91, 102, 120, 30];
}

export const HIDDEN: RGBA = [0, 0, 0, 0];

export function cssGradient(scale: "viridis" | "mako" | "npv", dark: boolean): string {
  const toCss = (c: number[]) => `rgb(${c.map(Math.round).join(",")})`;
  if (scale === "npv") {
    return `linear-gradient(90deg, ${toCss(NPV_NEG)}, ${toCss(dark ? NPV_MID_DARK : NPV_MID_LIGHT)}, ${toCss(NPV_POS)})`;
  }
  const n = 8;
  const stops = Array.from({ length: n }, (_, i) => toCss(sequential(i / (n - 1), scale, dark)));
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}
