"""
Joint plan of several new sites ("Plan together" on the ranking page).

The ranking scores every cell on its own: each new point sees only today's charging points. Built together, the
sites compete with each other. How much, the model cannot say: it learned competition from where chargers stand
today (more chargers where more people charge), so a new station next door changes its prediction only a little
and sometimes raises it. The status archive can: when a new site of the same kind opened within 1 km, existing
sites lost about 20 % (DC) or 7 % (AC) of their occupancy in the following year, compared with sites without a
new neighbour; beyond 1 km there was no clear effect (scripts/competition_effect.py, docs/methodology.md).

The plan picks greedily: among the eligible cells with a break-even chance of at least the minimum, the one with
the highest NPV; then every cell within 1 km of it loses that share of its occupancy (once per planned neighbour),
its NPV and chance are computed again, and the next pick follows. Optionally, planned sites keep a minimum
distance from each other (min_spacing_km). For comparison, the ranking's top n is valued the same way.

The business case is passed in as a function, so the search runs without the app (tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

MAX_SITES = 15
# Share of its occupancy an existing site loses when a new site of the same kind opens within RADIUS_KM
# (difference in differences, first year after the opening; scripts/competition_effect.py, run of 6.12.2026).
LOSS = {"AC": 0.073, "DC": 0.199}
RADIUS_KM = 1.0
SOURCE = "SFOE status archive 2022–2026, scripts/competition_effect.py"

# occupancy, cells idx -> (npv, chance) of those cells
Score = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def kind(charger: str) -> str:
    """AC for ac_22, DC for the fast chargers (the kinds of competition_effect.py)."""
    return "AC" if charger.startswith("ac") else "DC"


@dataclass
class Cells:
    """Where the new point of each cell stands (LV95)."""
    E: np.ndarray
    N: np.ndarray

    @classmethod
    def from_sites(cls, E: np.ndarray, N: np.ndarray) -> "Cells":
        return cls(np.asarray(E, float), np.asarray(N, float))

    def km(self, i: int) -> np.ndarray:
        """Distance of every cell's new point to the one of cell i (km)."""
        return np.hypot(self.E - self.E[i], self.N - self.N[i]) / 1000


def _together(cells: Cells, idx: list[int], occ0: np.ndarray, keep: float,
              radius_km: float) -> tuple[np.ndarray, list[list[int]]]:
    """Occupancy of each site of idx when all of idx are built, and which of the others are within radius_km."""
    by = [[j for j in idx if j != i and cells.km(i)[j] <= radius_km + 1e-9] for i in idx]
    occ = np.array([occ0[i] * keep ** len(b) for i, b in zip(idx, by)], dtype=float)
    return occ, by


def plan(n: int, eligible: np.ndarray, occ0: np.ndarray, cells: Cells, score: Score, loss: float,
         min_chance: float, min_spacing_km: float = 0.0, radius_km: float = RADIUS_KM) -> dict:
    """
    Up to n sites, picked one after the other among the eligible cells: highest NPV among the cells with a
    break-even chance of at least min_chance, at least min_spacing_km from every site picked before. Each pick
    takes the share loss of the occupancy of the cells within radius_km. Returns the picks (index, occupancy and
    score when picked and with the whole plan) and, for comparison, the top n of the ranking built together.
    """
    n = int(min(max(n, 1), MAX_SITES))
    keep = 1.0 - float(loss)
    occ0 = np.asarray(occ0, float)
    occ = occ0.copy()
    ok = np.asarray(eligible, bool) & np.isfinite(occ)
    npv = np.full(len(occ), -np.inf)
    chance = np.full(len(occ), np.nan)
    idx = np.flatnonzero(ok)
    if len(idx):
        npv[idx], chance[idx] = score(occ[idx], idx)
    npv0, chance0 = npv.copy(), chance.copy()
    neighbours = np.zeros(len(occ), dtype=int)   # planned sites within radius_km
    free = ok.copy()
    picks: list[dict] = []
    chosen: list[int] = []
    for _ in range(n):
        cand = free & (np.nan_to_num(chance, nan=-1) >= min_chance - 1e-9) & np.isfinite(npv)
        if not cand.any():
            break
        i = int(np.flatnonzero(cand)[np.argmax(npv[cand])])
        picks.append({"index": i, "occupancy_at_pick": float(occ[i]), "npv_at_pick": float(npv[i]),
                      "chance_at_pick": float(chance[i])})
        chosen.append(i)
        free[i] = False
        d_km = cells.km(i)
        if min_spacing_km > 0:
            free &= d_km >= min_spacing_km
        near = d_km <= radius_km + 1e-9
        neighbours[near] += 1
        hit = np.flatnonzero(near & free)
        if len(hit) and keep != 1.0:
            occ[hit] = occ0[hit] * keep ** neighbours[hit]
            npv[hit], chance[hit] = score(occ[hit], hit)

    final, by = _together(cells, chosen, occ0, keep, radius_km)
    if chosen:
        f_npv, f_chance = score(final, np.asarray(chosen))
    else:
        f_npv = f_chance = np.empty(0)
    for k, p in enumerate(picks):
        p.update(occupancy=float(final[k]), npv=float(f_npv[k]), chance=float(f_chance[k]),
                 occupancy_alone=float(occ0[p["index"]]), npv_alone=float(npv0[p["index"]]),
                 chance_alone=float(chance0[p["index"]]), competes_with=[chosen.index(j) for j in by[k]])

    # the ranking's top n (same eligibility, no spacing), built together
    rank = ok & (np.nan_to_num(chance0, nan=-1) >= min_chance - 1e-9) & np.isfinite(npv0)
    top = [int(i) for i in np.flatnonzero(rank)[np.argsort(-npv0[rank], kind="stable")][:n]]
    t_occ, t_by = _together(cells, top, occ0, keep, radius_km)
    t_npv, t_chance = score(t_occ, np.asarray(top)) if top else (np.empty(0), np.empty(0))
    return {
        "picks": picks,
        "ranking_top": [{"index": i, "occupancy_alone": float(occ0[i]), "npv_alone": float(npv0[i]),
                         "chance_alone": float(chance0[i]), "occupancy": float(t_occ[k]), "npv": float(t_npv[k]),
                         "chance": float(t_chance[k]),
                         "competes_with": [top.index(j) for j in t_by[k]]}
                        for k, i in enumerate(top)],
    }
