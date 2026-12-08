/**
 * Swiss address search for "Your sites": the swisstopo GeoAdmin API (SearchServer, official building addresses),
 * called from the browser. Free, no key, open to other origins; data © swisstopo. The typed text goes to
 * api3.geo.admin.ch, not to our backend.
 */
export const GEOADMIN_SEARCH = "https://api3.geo.admin.ch/rest/services/api/SearchServer";
const LIMIT = 6;

export interface AddressHit {
  id: string;
  street: string;
  town: string;
  /** "Bundesplatz 3, 3011 Bern" */
  label: string;
  lat: number;
  lon: number;
}

interface SearchResponse {
  results?: {
    id?: number | string;
    attrs?: { label?: string; lat?: number; lon?: number };
  }[];
}

/** Text of a label fragment: tags dropped, the few entities the API uses decoded. Never rendered as HTML. */
function plain(s: string): string {
  return s
    .replace(/<[^>]*>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/\s+/g, " ")
    .trim();
}

/** The API marks postcode and town in bold: "Bundesplatz 3 <b>3011 Bern</b>". */
export function splitLabel(raw: string): { street: string; town: string } {
  const m = raw.match(/^(.*?)<b>(.*?)<\/b>\s*$/);
  return m ? { street: plain(m[1]), town: plain(m[2]) } : { street: plain(raw), town: "" };
}

export async function searchAddresses(text: string, signal?: AbortSignal): Promise<AddressHit[]> {
  const q = new URLSearchParams({
    searchText: text,
    type: "locations",
    origins: "address",
    limit: String(LIMIT),
    sr: "2056",
  });
  const res = await fetch(`${GEOADMIN_SEARCH}?${q}`, { signal });
  if (!res.ok) throw new Error(`address search: HTTP ${res.status}`);
  const body = (await res.json()) as SearchResponse;
  const hits: AddressHit[] = [];
  for (const r of body.results ?? []) {
    const a = r.attrs;
    if (!a?.label || !Number.isFinite(a.lat) || !Number.isFinite(a.lon)) continue;
    const { street, town } = splitLabel(a.label);
    hits.push({
      id: String(r.id ?? hits.length),
      street,
      town,
      label: town ? `${street}, ${town}` : street,
      lat: a.lat as number,
      lon: a.lon as number,
    });
  }
  return hits;
}
