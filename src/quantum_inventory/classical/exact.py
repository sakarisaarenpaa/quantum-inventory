"""Phase 0 — exact classical ground truth by full enumeration.

Enumerates all L**N demand scenarios and all feasible recourse vectors z
(sum_i z_i <= y_0) to compute the exact expected value function phi(x) and
total objective o(x) = f(x) + phi(x) for every candidate first-stage
allocation x = (y_0, y_1..y_N).  Everything downstream (Monte Carlo, DQA,
QAE) validates against this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..cost_tables import CostParams, all_store_tables, first_stage_cost
from ..demand_model import LatentMixtureDemand


def recourse_grid(n_stores: int, n_recourse: int, y0: int) -> np.ndarray:
    """All feasible recourse vectors z with sum_i z_i <= y0, shape (Nz, N)."""
    grid = np.array(list(product(range(n_recourse), repeat=n_stores)), dtype=int)
    return grid[grid.sum(axis=1) <= y0]


def _cost_matrix(
    tables: np.ndarray, y0: int, scenario_bins: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Total second-stage cost of every (scenario, feasible z) pair.

    Returns ``(total, zgrid)`` with ``total[s, c] = sum_i tables[i, bins[s, i],
    zgrid[c, i]]``, shape (Nscen, Nz).
    """
    n_stores, _, n_recourse = tables.shape
    zgrid = recourse_grid(n_stores, n_recourse, y0)
    total = np.zeros((scenario_bins.shape[0], zgrid.shape[0]))
    for i in range(n_stores):
        total += tables[i][scenario_bins[:, i][:, None], zgrid[None, :, i]]
    return total, zgrid


def scenario_recourse(
    tables: np.ndarray, y0: int, scenario_bins: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact recourse solve for every scenario.

    Parameters
    ----------
    tables: per-store cost tables, shape (N, L, Z).
    y0: DC reserve (recourse budget).
    scenario_bins: demand scenarios, shape (Nscen, N).

    Returns
    -------
    (Q, z_star): optimal second-stage cost per scenario, shape (Nscen,),
    and one optimal recourse vector per scenario, shape (Nscen, N).
    """
    total, zgrid = _cost_matrix(tables, y0, scenario_bins)
    best = total.argmin(axis=1)
    return total[np.arange(total.shape[0]), best], zgrid[best]


def recourse_cost_dp(tables: np.ndarray, y0: int, scenario_bins: np.ndarray) -> np.ndarray:
    """Optimal second-stage cost per scenario by knapsack DP over stores.

    Same costs as :func:`scenario_recourse` (cross-checked in tests) but
    O(N * y0 * Z) per scenario instead of O(Z**N), so it stays feasible at
    large store counts where the z-grid enumeration explodes.  Returns cost
    only — use :func:`scenario_recourse` when the optimal z* is needed.

    ``dp[:, b]`` is the min cost of the stores processed so far using at most
    ``b`` units of reserve; each store extends it by one bounded-knapsack step.
    """
    n_stores, _, n_recourse = tables.shape
    dp = np.zeros((scenario_bins.shape[0], y0 + 1))
    for i in range(n_stores):
        costs_i = tables[i][scenario_bins[:, i]]              # (Nscen, Z)
        new = np.full_like(dp, np.inf)
        for z in range(min(n_recourse, y0 + 1)):
            new[:, z:] = np.minimum(new[:, z:], dp[:, : y0 + 1 - z] + costs_i[:, z : z + 1])
        dp = new
    return dp[:, y0]


def expected_value_function(
    model: LatentMixtureDemand, tables: np.ndarray, y0: int
) -> float:
    """Exact phi(x) = E_xi[Q(x, xi)] by enumeration."""
    bins, probs = model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    return float(probs @ q)


def tail_probability(
    model: LatentMixtureDemand, tables: np.ndarray, y0: int, thresh: float
) -> float:
    """Exact P(Q(x, xi) >= thresh) by enumeration (DP recourse per scenario)."""
    bins, probs = model.scenarios()
    return float(probs @ (recourse_cost_dp(tables, y0, bins) >= thresh))


def select_tail_threshold(
    model: LatentMixtureDemand, tables: np.ndarray, y0: int, target_p: float
) -> tuple[float, float]:
    """Threshold t whose exact tail probability P(Q >= t) is closest to target.

    Q takes finitely many values, so p jumps between candidates; returns
    ``(thresh, p_exact)`` for the achievable p nearest ``target_p``.
    """
    bins, probs = model.scenarios()
    q = recourse_cost_dp(tables, y0, bins)
    order = np.argsort(q)
    q_sorted, p_sorted = q[order], probs[order]
    suffix = np.cumsum(p_sorted[::-1])[::-1]          # suffix[i] = P(Q >= q_sorted[i])
    firsts = np.concatenate([[0], np.flatnonzero(np.diff(q_sorted)) + 1])
    idx = firsts[np.argmin(np.abs(suffix[firsts] - target_p))]
    return float(q_sorted[idx]), float(suffix[idx])


def q_bounds(model: LatentMixtureDemand, tables: np.ndarray, y0: int) -> tuple[float, float]:
    """Exact (ql, qu): min/max total second-stage cost over feasible (xi, z).

    These are the per-candidate normalization bounds the QAE oracle needs
    (paper Eq. 30); tighter bounds give better effective precision.
    """
    bins, _ = model.scenarios()
    total, _ = _cost_matrix(tables, y0, bins)
    return float(total.min()), float(total.max())


@dataclass(frozen=True)
class CandidateResult:
    """Exact evaluation of one first-stage candidate x = (y0, y)."""

    y0: int
    y: tuple[int, ...]
    first_stage: float
    phi: float
    objective: float


@dataclass(frozen=True)
class ExactSolution:
    """Exact o(x) over the whole candidate grid, plus the optimizer."""

    candidates: tuple[CandidateResult, ...]

    @property
    def best(self) -> CandidateResult:
        return min(self.candidates, key=lambda c: c.objective)


def enumerate_allocations(
    total_stock: int, n_stores: int, y_max: int | None = None
) -> list[tuple[int, tuple[int, ...]]]:
    """All (y0, y) with y0 + sum_i y_i == total_stock and 0 <= y_i <= y_max."""
    cap = total_stock if y_max is None else min(y_max, total_stock)
    out = []
    for y in product(range(cap + 1), repeat=n_stores):
        y0 = total_stock - sum(y)
        if y0 >= 0:
            out.append((y0, y))
    return out


def solve(
    model: LatentMixtureDemand,
    params: CostParams,
    total_stock: int,
    n_recourse: int,
    y_max: int | None = None,
) -> ExactSolution:
    """Exact two-stage solve: enumerate x, compute o(x) = f(x) + phi(x)."""
    results = []
    for y0, y in enumerate_allocations(total_stock, model.n_stores, y_max):
        tables = all_store_tables(y, params, model.tail, model.n_levels, n_recourse)
        f = first_stage_cost(y0, y, params)
        phi = expected_value_function(model, tables, y0)
        results.append(
            CandidateResult(y0=y0, y=y, first_stage=f, phi=phi, objective=f + phi)
        )
    return ExactSolution(candidates=tuple(results))
