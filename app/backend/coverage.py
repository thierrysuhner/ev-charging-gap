"""
Coverage for municipalities ("Coverage" on the map; docs/methodology.md).

Who lacks charging nearby: EVs per hectare that cannot charge at home, and the smaller number that can charge
neither at home nor at work (SFOE shares per municipality, scripts/coverage_data.py), on hectares without a
public AC point within walking distance. "Potentially unserved": EVs per hectare are allocated by residents,
not counted, and chargers outside the SFOE data (customer car parks, companies) are missing.

Two ways to serve them, valued side by side: an AC point in walking distance (reaches the walking distance) or a
fast-charging hub (reaches HUB_RADIUS_M, a short drive). The new point of a cell stands where the app puts it
everywhere else (residents-weighted centre, plan.Cells).

Funding as a heuristic, not the real programmes. The funding gap is the smallest one-off contribution with which
the site pays off with the same chance as the gap rule (60 % by default): a contribution lowers the investment
franc for franc, so it is -NPV at the occupancy the site reaches with that chance (gaps.ChanceModel.reachable).
A public contribution of up to a share of the investment closes it or not, giving three stages:
  self          pays off without a contribution             -> tender it, maybe ask a concession fee
  contribution  the gap is at most the allowed contribution -> the gap in CHF is what it costs
  support       the gap is larger                           -> build only if coverage matters more than money

The plan picks greedily, like "Plan together": first the sites that pay off on their own (most EVs newly served),
then those the contribution closes, then those that need ongoing support (both by EVs per franc of funding
gap). Served hectares count only once; planned sites of the same kind within 1 km take the measured share of
each other's occupancy (plan.LOSS). The business case is passed in as a function, so everything here runs
without the app (tests).
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

log = logging.getLogger("app.coverage")

FILE = "coverage_hectares.parquet"
RADII_M = (300, 500, 750, 1000)        # walking distance to a public AC point
DEFAULT_RADIUS_M = 500
HUB_RADIUS_M = 2000                    # a fast-charging hub reaches EVs within a short drive
MEASURES = {"no_home_work": "ev_no_home_work", "no_home": "ev_no_home"}   # main number, upper bound
DEFAULT_MEASURE = "no_home_work"
SOLUTIONS = ("ac_22", "dc_50", "dc_150")
MIN_UNSERVED = 10                      # a cell "lacks charging" with at least this many potentially unserved EVs
MIN_GAIN = MIN_UNSERVED                # a planned site must newly serve at least this many EVs
MAX_CONTRIBUTION = 0.5
MAX_PLAN = 30
STAGES = ("self", "contribution", "support")
CHUNK = 2000                           # sites per ball query (bounds memory for the hub radius)

# occupancy, cell idx -> (stage, funding gap, npv, chance) of those cells
Score = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


def reach_m(solution: str, radius_m: float) -> float:
    """How far a new point serves: an AC point the walking distance, a fast-charging hub HUB_RADIUS_M."""
    return float(radius_m) if solution.startswith("ac") else float(HUB_RADIUS_M)


@dataclass
class Coverage:
    available: bool = False
    reason: str = "not loaded"
    E: np.ndarray = field(default_factory=lambda: np.empty(0))
    N: np.ndarray = field(default_factory=lambda: np.empty(0))
    ev: dict[str, np.ndarray] = field(default_factory=dict)   # measure -> EVs per hectare
    cell: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))   # hectare -> cell row (-1: none)
    dist_ac_m: np.ndarray = field(default_factory=lambda: np.empty(0))         # to the nearest public AC point
    site_E: np.ndarray = field(default_factory=lambda: np.empty(0))            # new point of each cell (LV95)
    site_N: np.ndarray = field(default_factory=lambda: np.empty(0))
    _tree: cKDTree | None = None
    _site_tree: cKDTree | None = None
    _cache: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.site_E)

    # ---------------------------------------------------------- per hectare and per cell
    def weights(self, measure: str, radius_m: float, cell_mask: np.ndarray | None = None) -> np.ndarray:
        """
        Potentially unserved EVs per hectare: no public AC point within radius_m. Only hectares of the app's cells
        count (optionally only some cells), so the totals match the map.
        """
        w = np.where((self.dist_ac_m > radius_m) & (self.cell >= 0), self.ev[measure], 0.0)
        if cell_mask is not None:
            w = np.where((self.cell >= 0) & cell_mask[np.maximum(self.cell, 0)], w, 0.0)
        return w

    def per_cell(self, values: np.ndarray) -> np.ndarray:
        """Sum of a hectare value per cell."""
        ok = self.cell >= 0
        return np.bincount(self.cell[ok], weights=values[ok], minlength=self.n_cells)

    def ball_sums(self, cells: np.ndarray, reach: float, weights: list[np.ndarray]) -> list[np.ndarray]:
        """For each cell of `cells`: sum of each weight over the hectares within `reach` of its new point."""
        cells = np.asarray(cells, dtype=int)
        out = [np.zeros(len(cells)) for _ in weights]
        if not len(cells) or self._tree is None:
            return out
        for start in range(0, len(cells), CHUNK):
            part = cells[start:start + CHUNK]
            lists = self._tree.query_ball_point(np.c_[self.site_E[part], self.site_N[part]], reach)
            lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
            if not lens.sum():
                continue
            flat = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(lens.sum()))
            ends = np.cumsum(lens)
            starts = ends - lens
            for k, w in enumerate(weights):
                cs = np.concatenate([[0.0], np.cumsum(w[flat])])
                out[k][start:start + len(part)] = cs[ends] - cs[starts]
        return out

    def gains(self, measure: str, radius_m: float, reach: float, cells: np.ndarray | None = None,
              cell_mask: np.ndarray | None = None) -> np.ndarray:
        """
        EVs a new point at each cell would newly serve: potentially unserved EVs within `reach`. Cached for the
        whole country (cell_mask None); with a mask (a canton) only EVs of the masked cells count.
        """
        if cell_mask is None:
            key = (measure, float(radius_m), float(reach))
            if key not in self._cache:
                self._cache[key] = self.ball_sums(np.arange(self.n_cells), reach,
                                                  [self.weights(measure, radius_m)])[0]
            full = self._cache[key]
            return full if cells is None else full[cells]
        idx = np.flatnonzero(cell_mask) if cells is None else np.asarray(cells, dtype=int)
        vals = self.ball_sums(idx, reach, [self.weights(measure, radius_m, cell_mask)])[0]
        if cells is not None:
            return vals
        out = np.zeros(self.n_cells)
        out[idx] = vals
        return out

    def summary(self) -> dict:
        if not self.available:
            return {"available": False, "reason": self.reason}
        return {"available": True, "radii_m": list(RADII_M), "default_radius_m": DEFAULT_RADIUS_M,
                "hub_radius_m": HUB_RADIUS_M, "solutions": list(SOLUTIONS), "min_unserved": MIN_UNSERVED, "max_contribution": MAX_CONTRIBUTION,
                "max_plan": MAX_PLAN, "hectares": int(len(self.E)),
                "ev_total": {m: round(float(v.sum())) for m, v in self.ev.items()}}


def build(hect: pd.DataFrame, cell_index: dict[str, int], ac_E: np.ndarray, ac_N: np.ndarray,
          site_E: np.ndarray, site_N: np.ndarray) -> Coverage:
    """Coverage from the hectare table (E, N, ev_no_home, ev_no_home_work), public AC points and cell sites."""
    E = hect["E"].to_numpy(float)
    N = hect["N"].to_numpy(float)
    ids = (np.floor(E / 1000).astype(int).astype(str).astype(object) + "_"
           + np.floor(N / 1000).astype(int).astype(str).astype(object))
    cell = np.fromiter((cell_index.get(c, -1) for c in ids), dtype=np.int64, count=len(ids))
    if len(ac_E):
        dist, _ = cKDTree(np.c_[ac_E, ac_N]).query(np.c_[E, N])
    else:
        dist = np.full(len(E), np.inf)
    ev = {m: hect[col].to_numpy(float) for m, col in MEASURES.items()}
    return Coverage(available=True, reason="", E=E, N=N, ev=ev, cell=cell, dist_ac_m=np.asarray(dist, float),
                    site_E=np.asarray(site_E, float), site_N=np.asarray(site_N, float),
                    _tree=cKDTree(np.c_[E, N]), _site_tree=cKDTree(np.c_[site_E, site_N]))


def load(folder: Path, cells: pd.DataFrame, points: pd.DataFrame | None, site_E: np.ndarray,
         site_N: np.ndarray, mock: bool = False) -> Coverage:
    """Read data/app/coverage_hectares.parquet; without it (or with test data) coverage is off."""
    f = folder / "app" / FILE
    if mock:
        return Coverage(reason="test data")
    if not f.exists():
        return Coverage(reason=f"{FILE} missing (scripts/coverage_data.py)")
    if points is None or not {"lat", "lon", "dc"} <= set(points.columns):
        return Coverage(reason="no charging points")
    try:
        hect = pd.read_parquet(f, columns=["E", "N", *MEASURES.values()])
    except Exception as e:  # noqa: BLE001
        log.warning("coverage: cannot read %s (%s)", f, e)
        return Coverage(reason=f"cannot read {FILE}")
    ac = points[~points["dc"].fillna(False).astype(bool)].dropna(subset=["lat", "lon"])
    t = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    ac_E, ac_N = t.transform(ac["lon"].to_numpy(float), ac["lat"].to_numpy(float))
    index = {cid: i for i, cid in enumerate(cells["cell_id"])}
    cov = build(hect, index, np.asarray(ac_E), np.asarray(ac_N), site_E, site_N)
    cov.gains(DEFAULT_MEASURE, DEFAULT_RADIUS_M, DEFAULT_RADIUS_M)   # warm the cache for the first map
    log.info("coverage: %d hectares, %d public AC points", len(hect), len(ac))
    return cov


def stages(gap: np.ndarray, allowed: float) -> np.ndarray:
    """0 self (no gap), 1 contribution (gap at most the allowed contribution), 2 support; -1 without prediction."""
    g = np.asarray(gap, float)
    s = np.where(g <= 0.5, 0, np.where(g <= allowed + 0.5, 1, 2))
    return np.where(np.isnan(g), -1, s)


def plan(cov: Coverage, n: int, measure: str, radius_m: float, reach: float, eligible: np.ndarray,
         occ0: np.ndarray, score: Score, loss: float, cell_mask: np.ndarray | None = None,
         competition_km: float = 1.0) -> dict:
    """
    Up to n sites that newly serve at least MIN_GAIN EVs: first among the cells that pay off on their own (stage
    self) the one that newly serves the most EVs, then among those the contribution closes, then among those that
    need ongoing support, the most EVs per franc of funding gap. Afterwards the EVs it
    serves no longer count, and planned sites within competition_km take the share `loss` of each other's
    occupancy (their stage is scored again). Returns the picks in order, scored with the whole plan (also the
    sites planned after them; the values at the pick as *_at_pick), and the EVs served before and after.
    """
    n = int(min(max(n, 1), MAX_PLAN))
    keep = 1.0 - float(loss)
    occ0 = np.asarray(occ0, float)
    occ = occ0.copy()
    ok = np.asarray(eligible, bool) & np.isfinite(occ)
    stage = np.full(cov.n_cells, -1)
    gap = np.full(cov.n_cells, np.nan)
    npv = np.full(cov.n_cells, np.nan)
    chance = np.full(cov.n_cells, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx):
        stage[idx], gap[idx], npv[idx], chance[idx] = score(occ[idx], idx)
    w = cov.weights(measure, radius_m, cell_mask)
    gain = np.zeros(cov.n_cells)
    if len(idx):
        gain[idx] = cov.ball_sums(idx, reach, [w])[0]
    before = float(w.sum())
    total = float(cov.ev[measure][(cov.cell >= 0) & (cell_mask[np.maximum(cov.cell, 0)]
                                                     if cell_mask is not None else True)].sum())
    neighbours = np.zeros(cov.n_cells, dtype=int)
    free = ok.copy()
    picks: list[dict] = []
    for _ in range(n):
        i = -1
        for want in (0, 1, 2):
            cand = free & (stage == want) & (gain >= MIN_GAIN)
            if cand.any():
                key = gain if want == 0 else gain / np.maximum(np.nan_to_num(gap, nan=np.inf), 1.0)
                i = int(np.flatnonzero(cand)[np.argmax(key[cand])])
                break
        if i < 0:
            break
        site = np.array([cov.site_E[i], cov.site_N[i]])
        picks.append({"index": i, "stage": int(stage[i]), "newly_served": float(gain[i]), "gap": float(gap[i]),
                      "occupancy": float(occ[i]), "npv": float(npv[i]), "chance": float(chance[i])})
        free[i] = False
        served = cov._tree.query_ball_point(site, reach) if cov._tree is not None else []
        if len(served):
            w[np.asarray(served, dtype=int)] = 0.0
        near_sites = np.asarray(cov._site_tree.query_ball_point(site, 2 * reach), dtype=int) \
            if cov._site_tree is not None else np.empty(0, dtype=int)
        upd = near_sites[free[near_sites]] if len(near_sites) else near_sites
        if len(upd):
            gain[upd] = cov.ball_sums(upd, reach, [w])[0]
        if keep != 1.0:
            d_km = np.hypot(cov.site_E - site[0], cov.site_N - site[1]) / 1000
            near = d_km <= competition_km + 1e-9
            neighbours[near] += 1
            hit = np.flatnonzero(near & free)
            if len(hit):
                occ[hit] = occ0[hit] * keep ** neighbours[hit]
                stage[hit], gap[hit], npv[hit], chance[hit] = score(occ[hit], hit)
    if picks and keep != 1.0:   # the whole plan: each pick also loses to the sites planned after it
        pi = np.array([p["index"] for p in picks])
        others = neighbours[pi] - 1
        o = occ0[pi] * keep ** others
        s, g, v, c = score(o, pi)
        for k, p in enumerate(picks):
            p.update(stage_at_pick=p["stage"], occupancy_at_pick=p["occupancy"], competes_with=int(others[k]),
                     stage=int(s[k]), gap=float(g[k]), npv=float(v[k]), chance=float(c[k]), occupancy=float(o[k]))
    served_total = sum(p["newly_served"] for p in picks)
    return {"picks": picks, "unserved_before": before, "unserved_after": max(before - served_total, 0.0),
            "ev_total": total}
