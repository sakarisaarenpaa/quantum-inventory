"""Phase 6 tail risk: DP recourse exactness, tail estimand, threshold oracle."""

import numpy as np
import pytest

from quantum_inventory.classical.exact import (
    recourse_cost_dp,
    scenario_recourse,
    select_tail_threshold,
    tail_probability,
)
from quantum_inventory.classical.variance_reduction import (
    estimate_tail_mc,
    estimate_tail_rqmc,
)
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams, all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand


def setup_case():
    inst = load_instance("baseline")
    y = (1, 1, 1)
    y0 = 3
    tables = all_store_tables(y, inst.params, inst.model.tail, 4, inst.n_recourse)
    return inst.model, tables, y0


def test_dp_matches_enumeration_baseline():
    model, tables, y0 = setup_case()
    bins, _ = model.scenarios()
    q_ref, _ = scenario_recourse(tables, y0, bins)
    np.testing.assert_allclose(recourse_cost_dp(tables, y0, bins), q_ref, atol=1e-12)


def test_dp_matches_enumeration_debug_small_all_budgets():
    inst = load_instance("debug_small", rho=0.5)
    tables = all_store_tables((1, 0), inst.params, inst.model.tail, 2, inst.n_recourse)
    bins, _ = inst.model.scenarios()
    for y0 in range(4):
        q_ref, _ = scenario_recourse(tables, y0, bins)
        np.testing.assert_allclose(recourse_cost_dp(tables, y0, bins), q_ref, atol=1e-12)


def test_dp_scales_to_many_stores():
    """At N=10 the z-grid enumeration is infeasible; DP must still be exact.

    Cross-check on a random scenario subset against per-scenario brute force
    over the (small-budget) feasible z set.
    """
    n_stores = 10
    model = LatentMixtureDemand.from_states(
        np.array([0.6, 0.4]),
        np.array([[0.8, 0.15, 0.05, 0.0], [0.2, 0.4, 0.3, 0.1]]),
        load_instance("baseline").model.tail,
        n_stores,
        rho=0.0,
    )
    params = CostParams(h0=0.1, h1=(0.15,) * n_stores, Kd=1.0, ce=0.2, p=4.0, h=0.5)
    tables = all_store_tables((1,) * n_stores, params, model.tail, 4, 4)
    y0 = 2
    rng = np.random.default_rng(4)
    bins = model.sample(rng, 50)
    q_dp = recourse_cost_dp(tables, y0, bins)
    # brute force: with y0=2 the feasible z vectors have at most 2 non-zero
    # units total — enumerate them directly
    from itertools import combinations_with_replacement

    for s in range(50):
        best = sum(tables[i, bins[s, i], 0] for i in range(n_stores))
        for alloc in combinations_with_replacement(range(n_stores), 2):
            z = np.zeros(n_stores, dtype=int)
            for i in alloc:
                z[i] += 1
            best = min(best, sum(tables[i, bins[s, i], z[i]] for i in range(n_stores)))
        for i in range(n_stores):  # single store gets 1 unit
            z_cost = sum(
                tables[j, bins[s, j], 1 if j == i else 0] for j in range(n_stores)
            )
            best = min(best, z_cost)
        assert q_dp[s] == pytest.approx(best, abs=1e-12)


def test_tail_probability_matches_direct_enumeration():
    model, tables, y0 = setup_case()
    bins, probs = model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    for t in (5.0, 10.0, 16.44):
        assert tail_probability(model, tables, y0, t) == pytest.approx(
            float(probs @ (q >= t)), abs=1e-12
        )


def test_select_tail_threshold_hits_achievable_probability():
    model, tables, y0 = setup_case()
    thresh, p = select_tail_threshold(model, tables, y0, target_p=0.02)
    assert p == pytest.approx(tail_probability(model, tables, y0, thresh), abs=1e-12)
    assert 0.005 < p < 0.05
    # no other achievable p is closer to the target
    bins, probs = model.scenarios()
    q = recourse_cost_dp(tables, y0, bins)
    achievable = {float(probs @ (q >= t)) for t in np.unique(q)}
    assert all(abs(p - 0.02) <= abs(other - 0.02) + 1e-15 for other in achievable)


def test_tail_mc_unbiased_within_band():
    model, tables, y0 = setup_case()
    thresh, p_exact = select_tail_threshold(model, tables, y0, target_p=0.02)
    est = estimate_tail_mc(model, tables, y0, thresh, 50_000, np.random.default_rng(13))
    assert est.phi_hat == pytest.approx(p_exact, abs=4 * est.stderr)


def test_tail_rqmc_beats_mc_only_modestly():
    """RQMC must stay unbiased on the indicator but its edge collapses here.

    Guards the Phase-6 claim in both directions: RQMC no worse than MC, yet
    far from the smooth-integrand gains (>10x) seen for E[Q].
    """
    from quantum_inventory.classical.variance_reduction import error_curve

    model, tables, y0 = setup_case()
    thresh, p_exact = select_tail_threshold(model, tables, y0, target_p=0.02)

    def mc_fn(m, rep):
        return estimate_tail_mc(
            model, tables, y0, thresh, m, np.random.default_rng(3000 + rep)
        ).phi_hat

    def rqmc_fn(m, rep):
        return estimate_tail_rqmc(model, tables, y0, thresh, m, seed=3000 + rep).phi_hat

    m = 4096
    rmse_mc = error_curve(mc_fn, p_exact, [m], n_reps=60)[m]
    rmse_q = error_curve(rqmc_fn, p_exact, [m], n_reps=60)[m]
    assert rmse_q < rmse_mc          # still an improvement...
    assert rmse_q > 0.15 * rmse_mc   # ...but nowhere near the smooth-case gains


def test_tail_rqmc_power_of_two_required():
    model, tables, y0 = setup_case()
    with pytest.raises(ValueError):
        estimate_tail_rqmc(model, tables, y0, 10.0, n_samples=100, seed=0)


def test_build_tail_problem_amplitude_is_tail_probability():
    """Statevector check: ancilla-|1> probability equals exact P(Q >= t)."""
    qiskit = pytest.importorskip("qiskit")  # noqa: F841
    from qiskit.quantum_info import Statevector

    from quantum_inventory.quantum.pipeline import build_tail_problem

    inst = load_instance("debug_small", rho=0.6)
    tables = all_store_tables((1, 0), inst.params, inst.model.tail, 2, inst.n_recourse)
    y0 = 1
    bins, probs = inst.model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    thresh = float(np.median(np.unique(q)))
    p_exact = float(probs @ (q >= thresh))
    prob = build_tail_problem(
        inst.model, inst.params, y0=y0, y=(1, 0), n_recourse=inst.n_recourse, thresh=thresh
    )
    assert prob.a_exact == pytest.approx(p_exact, abs=1e-12)
    assert prob.a_to_phi(0.3) == 0.3  # identity map: the amplitude IS the estimand
    a_sv = float(Statevector(prob.a_circuit).probabilities([prob.objective_qubit])[1])
    assert a_sv == pytest.approx(p_exact, abs=1e-9)
