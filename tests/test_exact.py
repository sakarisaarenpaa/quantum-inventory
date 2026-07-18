"""Phase 0 exact solver: newsvendor anchor, brute-force cross-check, pooling."""

from itertools import product

import numpy as np
import pytest

from quantum_inventory.classical.exact import (
    enumerate_allocations,
    expected_value_function,
    q_bounds,
    scenario_recourse,
    solve,
)
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams, all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution

TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))


def single_store_model() -> LatentMixtureDemand:
    """One store, one latent state — a plain discrete demand distribution."""
    pmf = np.array([[0.50, 0.25, 0.15, 0.10]])
    return LatentMixtureDemand.from_states(
        weights=np.array([1.0]), state_pmfs=pmf, tail=TAIL, n_stores=1, rho=0.0
    )


def test_newsvendor_anchor():
    """N=1, Kd=0, y0=0, no first-stage holding: discrete newsvendor.

    The optimal stocking level must be the smallest y with F(y) >= p/(p+h)
    under the TRUE (uncensored) demand distribution — this only holds if the
    censored-tail correction is right.
    """
    model = single_store_model()
    p, h = 4.0, 0.5
    params = CostParams(h0=0.0, h1=(0.0,), Kd=0.0, ce=0.2, p=p, h=h)

    true_pmf = model.true_marginal_pmf(0)
    cdf = np.cumsum(true_pmf)
    y_newsvendor = int(np.argmax(cdf >= p / (p + h)))

    costs = {}
    for y1 in range(len(true_pmf)):
        tables = all_store_tables((y1,), params, model.tail, model.n_levels, n_recourse=4)
        costs[y1] = expected_value_function(model, tables, y0=0)
        # cross-check against the analytic newsvendor objective
        analytic = sum(
            true_pmf[d] * (p * max(d - y1, 0) + h * max(y1 - d, 0))
            for d in range(len(true_pmf))
        )
        assert costs[y1] == pytest.approx(analytic, abs=1e-12)

    assert min(costs, key=costs.get) == y_newsvendor


def test_recourse_matches_independent_brute_force():
    """Vectorized recourse solve == naive nested-loop minimization."""
    inst = load_instance("baseline")
    y = (2, 1, 0)
    y0 = 3
    tables = all_store_tables(y, inst.params, inst.model.tail, 4, inst.n_recourse)
    bins, _ = inst.model.scenarios()
    q, z_star = scenario_recourse(tables, y0, bins)

    for s, xi in enumerate(bins):
        best = np.inf
        for z in product(range(inst.n_recourse), repeat=3):
            if sum(z) > y0:
                continue
            best = min(best, sum(tables[i, xi[i], z[i]] for i in range(3)))
        assert q[s] == pytest.approx(best, abs=1e-12)
        assert z_star[s].sum() <= y0


def test_q_bounds_bracket_all_scenario_costs():
    inst = load_instance("baseline")
    y = (1, 1, 1)
    y0 = 3
    tables = all_store_tables(y, inst.params, inst.model.tail, 4, inst.n_recourse)
    ql, qu = q_bounds(inst.model, tables, y0)
    bins, _ = inst.model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    assert ql <= q.min() + 1e-12
    assert q.max() <= qu + 1e-12
    assert ql < qu


def test_enumerate_allocations_partitions_stock():
    allocs = enumerate_allocations(total_stock=6, n_stores=3, y_max=3)
    assert all(y0 + sum(y) == 6 and y0 >= 0 for y0, y in allocs)
    assert all(max(y) <= 3 for _, y in allocs)
    assert len(set((y0, y) for y0, y in allocs)) == len(allocs)


def test_solve_baseline_and_risk_pooling_direction():
    """Risk pooling: optimal DC reserve shrinks as correlation rises.

    Under independent demand (rho=0) a central reserve pools staggered
    spikes; under comonotone demand (rho=1) all stores spike together and
    the reserve loses value.  Directional anchor from plan Sec. 2.
    """
    kd0 = CostParams(h0=0.1, h1=(0.15, 0.15, 0.15), Kd=0.0, ce=0.2, p=4.0, h=0.5)

    sol_indep = solve(load_instance("baseline", rho=0.0).model, kd0, 6, 4, y_max=3)
    sol_comon = solve(load_instance("baseline", rho=1.0).model, kd0, 6, 4, y_max=3)

    assert sol_indep.best.y0 >= sol_comon.best.y0
    # correlated demand cannot be cheaper to serve than independent demand here
    assert sol_indep.best.objective <= sol_comon.best.objective + 1e-9

    # objective bookkeeping is consistent on the full baseline solve
    inst = load_instance("baseline")
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    for cand in sol.candidates:
        assert cand.objective == pytest.approx(cand.first_stage + cand.phi, abs=1e-12)
    assert sol.best.objective == min(c.objective for c in sol.candidates)
