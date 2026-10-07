"""Phase 7 noise model: damped Grover oscillation, calibration, depth-capped MLAE."""

import numpy as np
import pytest

from quantum_inventory.classical.exact import scenario_recourse
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables

qiskit = pytest.importorskip("qiskit")  # noqa: F841


def tail_case():
    """The 6-qubit debug_small tail problem (density-matrix territory)."""
    from quantum_inventory.quantum.pipeline import build_tail_problem

    inst = load_instance("debug_small", rho=0.6)
    tables = all_store_tables((1, 0), inst.params, inst.model.tail, 2, inst.n_recourse)
    y0 = 1
    bins, _ = inst.model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    thresh = float(np.median(np.unique(q)))
    return build_tail_problem(
        inst.model, inst.params, y0=y0, y=(1, 0), n_recourse=inst.n_recourse, thresh=thresh
    )


def test_noiseless_grover_levels_match_rotation_law():
    """Anchors the measurement machinery to the exact Grover rotation law."""
    from quantum_inventory.quantum.noise import measure_grover_levels

    prob = tail_case()
    ks = [0, 1, 2, 3, 5, 8]
    theta = np.arcsin(np.sqrt(prob.a_exact))
    pts = measure_grover_levels(prob, ks, p2=0.0, method="density_matrix")
    for pt in pts:
        assert pt.stderr == 0.0
        assert pt.p1 == pytest.approx(np.sin((2 * pt.k + 1) * theta) ** 2, abs=1e-9)


def test_fit_damping_recovers_injected_lambda():
    from quantum_inventory.quantum.noise import GroverLevelPoint, damped_p, fit_damping

    a, lam, floor = 0.4, 0.07, 0.52
    ks = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]
    exact = [
        GroverLevelPoint(k=k, p1=float(damped_p(k, a, lam, floor)), stderr=0.0, shots=0)
        for k in ks
    ]
    fit = fit_damping(exact, a)
    assert fit.lam == pytest.approx(lam, rel=1e-6)
    assert fit.floor == pytest.approx(floor, rel=1e-6)
    assert fit.max_abs_residual < 1e-7

    rng = np.random.default_rng(7)
    sig = 0.01
    noisy = [
        GroverLevelPoint(
            k=k,
            p1=float(damped_p(k, a, lam, floor) + sig * rng.standard_normal()),
            stderr=sig,
            shots=100,
        )
        for k in ks
    ]
    fit_n = fit_damping(noisy, a)
    assert fit_n.lam == pytest.approx(lam, abs=3 * fit_n.lam_stderr)


def test_depolarizing_damping_exponential_and_linear():
    """The load-bearing claim: cx depolarizing produces a single-exponential
    damping of the Grover oscillation with lam linear in p2.  Everything the
    analytic sweep extrapolates rests on this, so it is checked exactly
    (density matrix, no sampling error) and in both directions: the fit must
    be adequate AND lam must double when p2 doubles.

    Measured note: the fitted floor is ~0.58 here, not exactly 1/2 — single
    error branches re-converge to a circuit-specific marginal; the fitted
    floor absorbs it and residuals stay ~0.5% absolute at the largest
    calibration rate.
    """
    from quantum_inventory.quantum.noise import fit_damping, measure_grover_levels

    prob = tail_case()
    ks = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]
    fits = {}
    for p2 in (2e-4, 4e-4):
        pts = measure_grover_levels(prob, ks, p2=p2, method="density_matrix")
        fits[p2] = fit_damping(pts, prob.a_exact)
        assert fits[p2].max_abs_residual < 8e-3
        assert fits[p2].lam > 0
    assert fits[4e-4].lam / fits[2e-4].lam == pytest.approx(2.0, rel=0.05)


def test_fit_damping_survives_precise_k0_point():
    """Regression: measured trajectory data from the 15-qubit baseline chain
    (Phase-7 run log, p2=3e-6).  The k=0 point is near-exact (stderr 4e-4)
    and the chain's effective floor is ~0.3, not ~0.5; without the
    model-sigma weight floor the fit pinned lam ~ 0.008 (alpha 0.14, max
    residual 0.29).  The fixed fit must recover alpha = lam/(p2*cx) near
    the exactly-measured small-scale value 0.84.
    """
    from quantum_inventory.quantum.noise import GroverLevelPoint, fit_damping

    a, p2, cx_unit = 0.0131745469, 3e-6, 19385.0
    logged = [(0, 0.0140, 0.0004), (2, 0.2553, 0.0157), (4, 0.5147, 0.0307),
              (8, 0.5027, 0.0360), (16, 0.3011, 0.0282), (24, 0.2955, 0.0296)]
    pts = [GroverLevelPoint(k=k, p1=p, stderr=s, shots=100) for k, p, s in logged]
    fit = fit_damping(pts, a)
    assert 0.5 < fit.lam / (p2 * cx_unit) < 1.4
    assert fit.max_abs_residual < 0.08
    assert 0.1 < fit.floor < 0.45


def test_local_fit_beats_global_over_estimator_depths():
    """Regression on the Part-D bias: the damping law is EFFECTIVE, so a fit
    spanning dead high-k points misprices the low-k range a depth-capped
    estimator samples.  Measured trajectory data, 15-qubit chain, p2=1e-5.
    """
    from quantum_inventory.quantum.noise import GroverLevelPoint, damped_p, fit_damping

    a = 0.0131745469
    # (k, p1, stderr) as measured, 100 trajectories per point
    measured = [(0, 0.0234, 0.0097), (1, 0.1334, 0.0217), (2, 0.2379, 0.0268),
                (4, 0.3233, 0.0352), (8, 0.3410, 0.0353)]
    logged = {k: p for k, p, _ in measured}
    pts = [GroverLevelPoint(k=k, p1=p, stderr=s, shots=100) for k, p, s in measured]

    def worst_resid(fit, ks):
        return max(abs(float(damped_p(k, a, fit.lam, fit.floor)) - logged[k])
                   for k in ks)

    used = [0, 1, 2, 4]
    glob = fit_damping(pts, a)
    local = fit_damping(pts, a, k_max=4)
    assert worst_resid(glob, used) > 0.05          # global misprices the range...
    assert worst_resid(local, used) < 0.02         # ...local tracks it
    assert worst_resid(local, used) < 0.4 * worst_resid(glob, used)


def test_mlae_recovers_amplitude_noiseless():
    """Depth-capped MLAE on the exact simulator lands in the Cramer-Rao band.

    For Bernoulli rounds with p = sin^2((2k+1) theta) the Fisher information
    in theta is exactly 4 * sum shots * (2k+1)^2, independent of theta.
    """
    from quantum_inventory.quantum.mlae import mlae_schedule, run_mlae

    prob = tail_case()
    k_max, shots = 4, 100
    out = run_mlae(prob, k_max=k_max, shots=shots, seed=17)
    fisher = 4.0 * sum(shots * (2 * k + 1) ** 2 for k in mlae_schedule(k_max))
    theta = np.arcsin(np.sqrt(prob.a_exact))
    sigma_a = abs(np.sin(2 * theta)) / np.sqrt(fisher)
    assert out.a_hat == pytest.approx(prob.a_exact, abs=4 * sigma_a)


def test_damped_likelihood_matters():
    """Noise-awareness does real work, guarded in both directions: with
    synthetic damped counts the matching-lam MLE is unbiased within band
    while the lam=0 MLE is biased far outside it.
    """
    from quantum_inventory.quantum.mlae import mlae_mle, mlae_schedule
    from quantum_inventory.quantum.noise import damped_p

    a, lam, floor, shots = 0.3, 0.15, 0.5, 2000
    rng = np.random.default_rng(11)
    for _ in range(5):
        counts = [
            (k, int(rng.binomial(shots, float(damped_p(k, a, lam, floor)))), shots)
            for k in mlae_schedule(8)
        ]
        assert mlae_mle(counts, lam=lam, floor=floor) == pytest.approx(a, abs=0.02)
        assert abs(mlae_mle(counts, lam=0.0) - a) > 0.1


def test_budget_schedule_guards_mode_hopping():
    """The depth policy composes both caps and actually removes the outlier
    replications that dominate RMSE when rounds are shot-starved.
    """
    from quantum_inventory.quantum.mlae import (
        budget_schedule,
        max_grover_power,
        synthetic_mlae_errors,
    )

    a = 0.0131745469
    # noiseless: budget cap binds — every round keeps >= 100 shots
    k_max, shots = budget_schedule(32_768, lam=0.0)
    assert shots >= 100 and k_max > 0
    # noisy: the noise cap binds well below the budget cap
    lam = 0.165
    k_noisy, _ = budget_schedule(32_768, lam=lam)
    assert k_noisy == max_grover_power(lam)
    # the guard removes mode-hopping outliers at equal budget
    _, errs_guard = synthetic_mlae_errors(a, 0.0, k_max, shots, 100, seed=5)
    _, errs_starved = synthetic_mlae_errors(a, 0.0, 302, 20, 100, seed=5)
    assert np.sqrt(np.mean(errs_guard**2)) < 0.3 * np.sqrt(np.mean(errs_starved**2))
    assert np.max(np.abs(errs_guard)) < 1e-3 < np.max(np.abs(errs_starved))


def test_query_accounting():
    from quantum_inventory.quantum.mlae import run_mlae

    prob = tail_case()
    out = run_mlae(prob, k_max=2, shots=10, seed=3)
    assert out.oracle_queries == 10 * (1 + 3 + 5)   # schedule [0, 1, 2]


def test_basis_cache_releases_dead_problems():
    """basis_pair must not keep every PreparedProblem alive for the session."""
    import gc

    from quantum_inventory.quantum import noise

    prob = tail_case()
    noise.basis_pair(prob)
    key = id(prob)
    assert key in noise._basis_cache
    del prob
    gc.collect()
    assert key not in noise._basis_cache
