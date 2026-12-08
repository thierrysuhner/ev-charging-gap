# App

The web app lives in `app/`. It has a FastAPI backend and a Next.js frontend, which is exported as static files and
served by the backend in production. [architecture.md](architecture.md) shows how the parts connect,
[api.md](api.md) lists the endpoints and [deployment.md](deployment.md) explains the deployment.

## Run it

```bash
make install    # once: Python packages (requirements.txt) and Node packages (app/frontend)
make dev        # backend http://localhost:8000 (reload on change) + frontend http://localhost:3000
make serve      # production mode: static build, then one service on http://localhost:8000
make test       # backend tests
make check      # backend tests + frontend typecheck, lint and build
```

Requirements: Python 3.11+ (3.12 in Docker), Node.js 24. The frontend finds the API through `NEXT_PUBLIC_API_URL`
(`app/frontend/.env.development` = `http://localhost:8000`, `.env.production` empty = same origin).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `APP_PROJECT_DIR` | the repository | base folder for `scripts/` and `docs/SOURCES.md` |
| `APP_DATA_DIR` | `<project>/data` | data folder; the backend tries `cells/` + `model/`, then `app/`, then test data |
| `APP_FRONTEND_DIR` | `app/frontend/out` | static frontend export served on `/` (production) |
| `APP_CACHE_DIR` | `app/backend/.cache` | cache for generated test data |
| `APP_BUSINESS_MODULE` | `scripts/business_case.py` | another business-case module with the same interface |
| `APP_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | allowed origins in development |
| `APP_LOG_LEVEL` | `INFO` | log level of the backend |
| `NEXT_PUBLIC_API_URL` | see above | API base URL for the frontend (build time) |

Example: `APP_DATA_DIR=/path/to/data make dev`.

## Backend (`app/backend/`)

| Module | Responsibility |
|---|---|
| `main.py` | FastAPI app, request models, all endpoints, serving the static frontend |
| `config.py` | paths, data contracts (`CELL_COLUMNS`, prediction columns), slider ranges (`PARAM_SPECS`), cantons |
| `data.py` | loads cells, predictions and charging points once at start-up (real files → `data/app/` → test data) |
| `schema.py` | checks a data file against its contract and explains what does not fit |
| `mock_data.py` | test data in the contract schema for the whole of Switzerland |
| `business.py` | loads `scripts/business_case.py`, falls back to `business_stub.py` |
| `business_stub.py` | placeholder business case with the same interface |
| `energy.py` | electricity price per cell from the ElCom tariffs of its municipality |
| `gaps.py` | chance to break even (from out-of-fold model errors) and the distance to the nearest charging point of the same kind |
| `plan.py` | joint plan of several sites, with the estimated displacement between them ("Plan together") |
| `coverage.py` | Coverage view: unserved EVs, solutions, funding stages and coverage planning |
| `live.py` | own sites: CSV parsing (separators, decimal comma, German/English columns, LV95/LV03/WGS84) and live prediction |
| `sources.py` | sources and licences from `docs/SOURCES.md` |

Tests in `app/backend/tests/` (pytest, run from `app/backend` or with `make test`): API, contracts and business
module, gap rule, energy prices, planning, coverage, live model. They use the data in `data/app/` and also run with
pandas 3, as in CI and Docker.

## Frontend (`app/frontend/`)

Next.js (App Router) with a static export, TypeScript (strict), Tailwind CSS, MapLibre GL with deck.gl for the cells,
Framer Motion, Lucide icons and Liquid Glass UI for the controls.

| Route | File | Content |
|---|---|---|
| `/` | `app/page.tsx` → `components/map/MapApp.tsx` | map with sidebar, key figures, legend and detail panel, in the two views "Fast charging" and "Coverage". Coverage always counts the EVs that can charge neither at home nor at work, and its public contribution replaces the subsidy per point. Four map metrics (gap, chance, occupancy, NPV). Both views share the canton filter and the minimum chance. Three business-case sliders (`lib/params.ts`: electricity price, growth, discount rate); the other assumptions keep their defaults |
| `/site?cell=<id>` | `app/site/page.tsx` → `components/site/SiteDetail.tsx` | site detail (query parameter, because the export is static): chance, NPV and payback per charger type (a gap from `min_chance` in the link, else the default), occupancy with band, robustness (crash test in one line, tipping points), full business case (collapsed), location features of the model, charging points nearby |
| `/ranking` | `app/ranking/page.tsx` → `components/RankingTable.tsx`, `PlanView.tsx` | ranking and "Plan together" |
| `/sites` | `app/sites/page.tsx` → `components/sites/MySites.tsx`, `AddressSearch.tsx` | own sites: upload, single sites by address or coordinates, table, CSV download |
| `/method` | `app/method/page.tsx` → `components/MethodPage.tsx` | how it works (three steps), accuracy (band, backtest, rank correlation), limitations, sources; technical details only with test data, the stub or contract problems |

| Folder / file | Content |
|---|---|
| `components/Chrome.tsx` | page frame: navigation with sliding lens, appearance (system, light, dark), link to *Method & data* |
| `components/map/` | `MapCanvas` (MapLibre + deck.gl), `Sidebar`, `Overlays` and `CoverageOverlays` (key figures, legend, panels) |
| `components/site/` | site detail, occupancy chart (`SiteCharts`), tipping points and crash test (`Robustness`) |
| `components/SegmentedControl.tsx`, `Slider.tsx` | our wrappers around the kit's tabs and range slider |
| `components/liquid-glass/` | Liquid Glass UI kit (installed with the shadcn CLI, not linted; our edits listed below) |
| `lib/api.ts` | typed API client, response types |
| `lib/strings.ts` | all UI texts (English), kept in one place so the app can be translated |
| `lib/params.ts` | the business-case assumptions shown as sliders (map, *Your sites*) |
| `lib/colors.ts`, `lib/cellColors.ts` | colour scales of the map |
| `lib/mapStyle.ts` | swisstopo light basemap |
| `lib/geocode.ts` | address search for single sites: swisstopo GeoAdmin API (`SearchServer`, official building addresses), called from the browser; the typed address goes to api3.geo.admin.ch, not to our backend |
| `lib/format.ts`, `lib/hooks.ts`, `lib/prefs.tsx` | number formats, data hooks, appearance and motion preferences |
| `app/globals.css` | design tokens (colours, glass materials, radii) |
| `app/icon.svg`, `app/favicon.ico` | logo: lightning bolt in a «Volt» circle |

## Where to change things

| What | File |
|---|---|
| UI texts | `app/frontend/lib/strings.ts` |
| Colours, glass materials | `app/frontend/app/globals.css`; map scales in `lib/colors.ts`, `lib/cellColors.ts` |
| Basemap | `app/frontend/lib/mapStyle.ts` |
| Data contract, slider ranges | `app/backend/config.py` |
| Business-case assumptions and their sources | `scripts/business_case.py` (`DEFAULTS`, `RANGES`) |
| Gap rule (chance) | `app/backend/gaps.py`; default minimum chance in `main.py` |
| Cannibalisation shares | `app/backend/plan.py` (`LOSS`, `RADIUS_KM`) |
| Coverage radii, hub radius, minimum EVs | `app/backend/coverage.py` |
| Data sources shown on the method page | `docs/SOURCES.md` |

## Design

We took the principles of Apple's "Liquid Glass" materials as inspiration, but use no Apple assets, SF Symbols or
SF Pro fonts.

The map is the content layer and runs edge to edge. Glass appears only on the functional layer: sidebar, key
figures, segmented controls, legend and detail panel. There is no glass on content and no glass on glass.
`glass-regular` is for everything with text, `glass-clear` for small controls over the map.

The colour scheme is called «Alpine Volt»:

- neutral light #F3F5F8 with text #0E1726, neutral dark #070B14 with text #E9EEF5
- accent «Volt» #0B8F7C (light) / #12C2A8 (dark), only for the main action, selection and focus
- gaps in amber #FFB020
- continuous scales viridis / mako, NPV diverging orange #E66101 → neutral → blue #2C7BB6 (colour-blind safe)

Text uses the system font with Inter as fallback, and figures use `tabular-nums`.

The controls come from [Liquid Glass UI](https://liquidglass.onemorethink.dev) (MIT, drawn in WebGL2): segmented
controls (`GlassTabs`), sliders (`RangeSlider`), zoom (`GlassButtonGroup`), navigation (links with the sliding
`GlassLens`), actions (`GlassButton`), canton (`GlassSelect` with `tempo="quick"`: open in 250 ms, closed in 200) and
switches (`Switch`). We made six edits to the kit, which have to be redone after an update:
- `RangeSlider` takes `format` and `describedBy`.
- The focus ring comes from `--glass-focus`.
- `GlassSelect` has `size="md"`.
- The press light takes the colour of `--glass-glow` (`engine.ts`, uniform `uGlowTint`).
- `GlassLens` also accepts options marked `data-glass-option`.
- A closing select skips the frames in which its options came in (`glass-popup.tsx`, `rested`), so the empty glass no
  longer lingers after a pick.

## Accessibility

- Text contrast at least 4.5:1 in both themes, visible focus on every control, full keyboard operation.
- `prefers-reduced-motion` (lens and transitions jump instead of sliding), `prefers-reduced-transparency` and
  `prefers-contrast` from the system settings.
- Sliders announce their formatted value (CHF, %, years) and link their help text.
- We aim for a Lighthouse accessibility score of at least 95.
