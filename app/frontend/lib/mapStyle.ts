/**
 * Basemap: swisstopo Light Basemap (vector tiles). Dark mode recolours the same style
 * (lightness inverted, desaturated). If swisstopo is not reachable: OpenFreeMap (OSM) styles.
 */
import type { StyleSpecification } from "maplibre-gl";

export const SWISSTOPO_LIGHT =
  "https://vectortiles.geo.admin.ch/styles/ch.swisstopo.lightbasemap.vt/style.json";
export const FALLBACK_LIGHT = "https://tiles.openfreemap.org/styles/positron";
export const FALLBACK_DARK = "https://tiles.openfreemap.org/styles/dark";

export const ATTRIBUTION_SWISSTOPO = [
  '<a href="https://www.swisstopo.admin.ch/en/home.html" target="_blank" rel="noopener">© swisstopo</a>',
  '<a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a>',
];
export const ATTRIBUTION_FALLBACK = [
  '<a href="https://openfreemap.org" target="_blank" rel="noopener">OpenFreeMap</a>',
  '<a href="https://www.openmaptiles.org/" target="_blank" rel="noopener">© OpenMapTiles</a>',
  '<a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">© OpenStreetMap contributors</a>',
];

export interface LoadedStyle {
  style: StyleSpecification | string;
  provider: "swisstopo" | "fallback";
  attribution: string[];
}

// ------------------------------------------------------------------ colour helpers
type RGBA = [number, number, number, number];

function parseColor(s: string): RGBA | null {
  const v = s.trim().toLowerCase();
  let m = v.match(/^#([0-9a-f]{3,8})$/);
  if (m) {
    const h = m[1];
    if (h.length === 3 || h.length === 4) {
      const c = h.split("").map((x) => parseInt(x + x, 16));
      return [c[0], c[1], c[2], h.length === 4 ? c[3] / 255 : 1];
    }
    if (h.length === 6 || h.length === 8) {
      const c = [0, 2, 4, 6].map((i) => parseInt(h.slice(i, i + 2), 16));
      return [c[0], c[1], c[2], h.length === 8 ? c[3] / 255 : 1];
    }
    return null;
  }
  m = v.match(/^rgba?\(([^)]+)\)$/);
  if (m) {
    const p = m[1].split(/[\s,/]+/).filter(Boolean).map(Number);
    if (p.length < 3 || p.some((x) => Number.isNaN(x))) return null;
    return [p[0], p[1], p[2], p[3] ?? 1];
  }
  m = v.match(/^hsla?\(([^)]+)\)$/);
  if (m) {
    const p = m[1].split(/[\s,/]+/).filter(Boolean).map((x) => parseFloat(x));
    if (p.length < 3) return null;
    const [r, g, b] = hslToRgb(p[0] / 360, p[1] / 100, p[2] / 100);
    return [r, g, b, p[3] ?? 1];
  }
  return null;
}

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  r /= 255;
  g /= 255;
  b /= 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h = max === r ? (g - b) / d + (g < b ? 6 : 0) : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  h /= 6;
  return [h, s, l];
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  if (s === 0) return [l * 255, l * 255, l * 255];
  const hue = (p: number, q: number, t: number) => {
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  return [hue(p, q, h + 1 / 3) * 255, hue(p, q, h) * 255, hue(p, q, h - 1 / 3) * 255];
}

/** Light map colour -> dark map colour (Alpine Volt night: deep blue-grey ground, light labels). */
function darken(c: RGBA, layerType: string, prop: string): string {
  const [h, s, l] = rgbToHsl(c[0], c[1], c[2]);
  let nl = 0.075 + (1 - l) * 0.78;
  let ns = s * 0.45;
  let nh = h;
  if (layerType === "line" && l > 0.85) nl = 0.2 + (l - 0.85) * 0.4; // roads: a bit above ground
  if (prop.includes("halo")) nl = Math.min(nl, 0.08);
  if (s < 0.08) {
    nh = 0.6; // tint greys towards the Alpine Volt blue-grey
    ns = 0.18;
  }
  if (s > 0.25 && h > 0.5 && h < 0.7) {
    nl = Math.min(nl, 0.18); // water stays dark blue
    ns = 0.35;
  }
  const [r, g, b] = hslToRgb(nh, Math.min(1, ns), Math.min(0.92, nl));
  return `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${c[3]})`;
}

function recolour(value: unknown, layerType: string, prop: string): unknown {
  if (typeof value === "string") {
    const c = parseColor(value);
    return c ? darken(c, layerType, prop) : value;
  }
  if (Array.isArray(value)) return value.map((v) => recolour(v, layerType, prop));
  if (value && typeof value === "object") {
    const o: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) o[k] = recolour(v, layerType, prop);
    return o;
  }
  return value;
}

export function toDark(style: StyleSpecification): StyleSpecification {
  return {
    ...style,
    layers: style.layers.map((layer) => {
      const paint = (layer as { paint?: Record<string, unknown> }).paint;
      if (!paint) return layer;
      const p: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(paint)) {
        p[k] = k.includes("color") ? recolour(v, layer.type, k) : v;
      }
      return { ...layer, paint: p } as typeof layer;
    }),
  };
}

// ------------------------------------------------------------------ loading
let lightCache: Promise<StyleSpecification> | null = null;

export async function loadStyle(dark: boolean): Promise<LoadedStyle> {
  try {
    lightCache ??= fetch(SWISSTOPO_LIGHT).then((r) => {
      if (!r.ok) throw new Error(String(r.status));
      return r.json() as Promise<StyleSpecification>;
    });
    const light = await lightCache;
    return { style: dark ? toDark(light) : light, provider: "swisstopo", attribution: ATTRIBUTION_SWISSTOPO };
  } catch {
    lightCache = null;
    return { style: dark ? FALLBACK_DARK : FALLBACK_LIGHT, provider: "fallback", attribution: ATTRIBUTION_FALLBACK };
  }
}
