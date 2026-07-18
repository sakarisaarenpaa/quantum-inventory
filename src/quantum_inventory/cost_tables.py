"""Per-store second-stage cost tables — single source of truth for costs.

Both the classical ground truth (Phase 0/1) and every quantum component
(H_Q diagonal, oracle angles) consume the tables built here, so the censored
top demand bin is corrected in exactly one place: the entry for bin L-1
("L-1 or more units") uses E[cost | demand >= L-1] under the tail
distribution, NOT cost(demand = L-1).  Getting this wrong biases the optimal
DC reserve downward and silently corrupts the correlation experiment
(implementation plan, pitfall 1).

Second-stage per-store cost for store i with first-stage push y_i, demand bin
b and recourse shipment z:

    f_i(b, z) = Kd * 1[z > 0] + ce * z
                + p * E[(D - y_i - z)^+ | b] + h * E[(y_i + z - D)^+ | b]

The fixed dispatch charge Kd is folded into the lookup table (no separate
binary variables), and only the constraint sum_i z_i <= y_0 couples stores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .demand_model import TailDistribution


@dataclass(frozen=True)
class CostParams:
    """Cost parameters of one problem instance.

    h0:  holding cost per unit of DC reserve (first stage)
    h1:  holding cost per unit pushed to each store (first stage), length N
    Kd:  fixed dispatch charge per store shipped to in recourse
    ce:  per-unit expedited shipping cost in recourse
    p:   per-unit shortage penalty (p > ce > 0)
    h:   per-unit leftover holding / markdown cost (second stage)
    """

    h0: float
    h1: tuple[float, ...]
    Kd: float
    ce: float
    p: float
    h: float

    def __post_init__(self) -> None:
        if not self.p > self.ce > 0:
            raise ValueError(f"need p > ce > 0, got p={self.p}, ce={self.ce}")
        if min(self.h0, self.h, self.Kd) < 0 or min(self.h1) < 0:
            raise ValueError("holding and dispatch costs must be non-negative")


def expected_shortage(demand_bin: int, on_hand: int, tail: TailDistribution, top_bin: int) -> float:
    """E[(D - on_hand)^+ | demand bin] with the censored-tail correction."""
    if demand_bin < top_bin:
        return float(max(demand_bin - on_hand, 0))
    return tail.expected_shortfall(on_hand)


def expected_excess(demand_bin: int, on_hand: int, tail: TailDistribution, top_bin: int) -> float:
    """E[(on_hand - D)^+ | demand bin] with the censored-tail correction."""
    if demand_bin < top_bin:
        return float(max(on_hand - demand_bin, 0))
    return tail.expected_excess(on_hand)


def store_cost_table(
    y_i: int,
    store: int,
    params: CostParams,
    tail: TailDistribution,
    n_levels: int,
    n_recourse: int,
) -> np.ndarray:
    """Second-stage cost table f_i(b, z) for one store, shape (L, Z).

    ``y_i`` (units pushed in the first stage) is baked in as a classical
    parameter; the first-stage holding cost itself is NOT included here.
    """
    top_bin = n_levels - 1
    table = np.empty((n_levels, n_recourse))
    for b in range(n_levels):
        for z in range(n_recourse):
            on_hand = y_i + z
            table[b, z] = (
                params.Kd * (z > 0)
                + params.ce * z
                + params.p * expected_shortage(b, on_hand, tail, top_bin)
                + params.h * expected_excess(b, on_hand, tail, top_bin)
            )
    return table


def all_store_tables(
    y: tuple[int, ...] | list[int] | np.ndarray,
    params: CostParams,
    tail: TailDistribution,
    n_levels: int,
    n_recourse: int,
) -> np.ndarray:
    """Stacked per-store tables for a first-stage push vector y, shape (N, L, Z)."""
    return np.stack(
        [
            store_cost_table(int(y_i), i, params, tail, n_levels, n_recourse)
            for i, y_i in enumerate(y)
        ]
    )


def first_stage_cost(y0: int, y: tuple[int, ...] | np.ndarray, params: CostParams) -> float:
    """f(x) = h0*y0 + sum_i h1_i*y_i."""
    if len(y) != len(params.h1):
        raise ValueError(f"push vector has {len(y)} stores, params.h1 has {len(params.h1)}")
    return float(params.h0 * y0 + np.dot(params.h1, y))
