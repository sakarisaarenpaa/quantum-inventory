"""Phase 5 variance reduction: uniform map exactness, unbiasedness, reduction."""

import numpy as np
import pytest

from quantum_inventory.classical.exact import expected_value_function, scenario_recourse
from quantum_inventory.classical.monte_carlo import estimate_phi
from quantum_inventory.classical.variance_reduction import (
    control_mean,
    control_values,
    error_curve,
    estimate_phi_antithetic,
    estimate_phi_control_variate,
    estimate_phi_rqmc,
)
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables


def setup_case():
    inst = load_instance("baseline")
    y = (2, 1, 1)
    y0 = 2
    tables = all_store_tables(y, inst.params, inst.model.tail, 4, inst.n_recourse)
    phi = expected_value_function(inst.model, tables, y0)
    return inst.model, tables, y0, phi


def test_bins_from_uniforms_matches_joint_pmf():
    model, _, _, _ = setup_case()
    rng = np.random.default_rng(7)
    u = rng.random((200_000, 1 + model.n_stores))
    samples = model.bins_from_uniforms(u)
    joint = model.joint_pmf()
    counts = np.zeros_like(joint)
    for row in samples:
        counts[tuple(row)] += 1
    np.testing.assert_allclose(counts / len(samples), joint, atol=5e-3)


def test_bins_from_uniforms_inverse_cdf_exact():
    """CDF-interval midpoints map to exactly the intended (state, bins) cell."""
    model, _, _, _ = setup_case()
    w_cdf = np.concatenate([[0.0], np.cumsum(model.weights)])
    c_cdf = np.concatenate(
        [np.zeros((model.n_states, model.n_stores, 1)), np.cumsum(model.cond_pmfs, axis=2)],
        axis=2,
    )
    for k in range(model.n_states):
        for bins in np.ndindex((model.n_levels,) * model.n_stores):
            if any(model.cond_pmfs[k, i, b] == 0.0 for i, b in enumerate(bins)):
                continue  # empty interval has no midpoint
            u = [0.5 * (w_cdf[k] + w_cdf[k + 1])]
            u += [0.5 * (c_cdf[k, i, b] + c_cdf[k, i, b + 1]) for i, b in enumerate(bins)]
            out = model.bins_from_uniforms(np.array([u]))
            assert tuple(out[0]) == bins
    # boundary convention matches sample(): u equal to a CDF edge is NOT above it
    edge = np.cumsum(model.weights)[0]
    u_edge = np.array([[edge] + [0.0] * model.n_stores])
    assert tuple(model.bins_from_uniforms(u_edge)[0]) == tuple(
        (0.0 > np.cumsum(model.cond_pmfs[0], axis=1)).sum(axis=1)
    )


def test_bins_from_uniforms_rejects_bad_shape():
    model, _, _, _ = setup_case()
    with pytest.raises(ValueError):
        model.bins_from_uniforms(np.zeros((5, model.n_stores)))  # missing latent column


def test_antithetic_pairing_correctness():
    model, tables, y0, _ = setup_case()
    est = estimate_phi_antithetic(model, tables, y0, n_samples=512, rng=np.random.default_rng(3))
    u = np.random.default_rng(3).random((256, 1 + model.n_stores))
    bins = model.bins_from_uniforms(np.vstack([u, 1.0 - u]))
    q, _ = scenario_recourse(tables, y0, bins)
    assert est.phi_hat == float((0.5 * (q[:256] + q[256:])).mean())
    with pytest.raises(ValueError):
        estimate_phi_antithetic(model, tables, y0, n_samples=511, rng=np.random.default_rng(3))


def test_antithetic_unbiased_within_band():
    model, tables, y0, phi_exact = setup_case()
    rng = np.random.default_rng(11)
    est = estimate_phi_antithetic(model, tables, y0, n_samples=20_000, rng=rng)
    assert est.phi_hat == pytest.approx(phi_exact, abs=4 * est.stderr)


def test_control_mean_matches_enumeration():
    model, tables, _, _ = setup_case()
    bins, probs = model.scenarios()
    assert control_mean(model, tables) == pytest.approx(
        float(probs @ control_values(tables, bins)), abs=1e-12
    )


def test_cv_unbiased_and_reduces_stderr():
    model, tables, y0, phi_exact = setup_case()
    est_cv = estimate_phi_control_variate(
        model, tables, y0, n_samples=4096, rng=np.random.default_rng(19)
    )
    est_mc = estimate_phi(model, tables, y0, n_samples=4096, rng=np.random.default_rng(19))
    assert est_cv.phi_hat == pytest.approx(phi_exact, abs=4 * est_cv.stderr)
    assert est_cv.stderr < est_mc.stderr


def test_rqmc_matches_joint_pmf_marginally():
    model, tables, y0, _ = setup_case()
    from scipy.stats import qmc

    u = qmc.Sobol(d=1 + model.n_stores, scramble=True, seed=5).random_base2(14)
    samples = model.bins_from_uniforms(u)
    for i in range(model.n_stores):
        emp = np.bincount(samples[:, i], minlength=model.n_levels) / len(samples)
        np.testing.assert_allclose(emp, model.marginal(i), atol=5e-3)


def test_rqmc_power_of_two_required():
    model, tables, y0, _ = setup_case()
    with pytest.raises(ValueError):
        estimate_phi_rqmc(model, tables, y0, n_samples=100, seed=0)


def test_antithetic_pairs_negatively_correlated():
    """The pairing mechanism must couple pair costs negatively.

    On this instance the reduction is modest (corr ~ -0.10, i.e. ~10 % lower
    variance) because the recourse cost is convex and promo-state-dominated,
    so we assert the mechanism deterministically on a large fixed sample
    instead of a noisy RMSE ordering.
    """
    model, tables, y0, _ = setup_case()
    u = np.random.default_rng(0).random((100_000, 1 + model.n_stores))
    qa, _ = scenario_recourse(tables, y0, model.bins_from_uniforms(u))
    qb, _ = scenario_recourse(tables, y0, model.bins_from_uniforms(1.0 - u))
    assert np.corrcoef(qa, qb)[0, 1] < -0.05


def test_variance_reduced_vs_plain_mc():
    """At fixed M, CV and RQMC must beat plain MC in RMSE by a wide margin."""
    model, tables, y0, phi_exact = setup_case()
    m, n_reps, base = 1024, 50, 1000

    def mc_fn(size, rep):
        return estimate_phi(model, tables, y0, size, np.random.default_rng(base + rep)).phi_hat

    def cv_fn(size, rep):
        return estimate_phi_control_variate(
            model, tables, y0, size, np.random.default_rng(base + rep)
        ).phi_hat

    def rqmc_fn(size, rep):
        return estimate_phi_rqmc(model, tables, y0, size, seed=base + rep).phi_hat

    def rqmc_cv_fn(size, rep):
        return estimate_phi_rqmc(
            model, tables, y0, size, seed=base + rep, control_variate=True
        ).phi_hat

    rmse = {
        name: error_curve(fn, phi_exact, [m], n_reps)[m]
        for name, fn in [
            ("mc", mc_fn),
            ("cv", cv_fn),
            ("rqmc", rqmc_fn),
            ("rqmc_cv", rqmc_cv_fn),
        ]
    }
    assert rmse["cv"] < 0.6 * rmse["mc"]
    assert rmse["rqmc"] < 0.5 * rmse["mc"]
    assert rmse["rqmc_cv"] < 0.5 * rmse["mc"]


def test_error_curve_generic_matches_monte_carlo_semantics():
    model, tables, y0, phi_exact = setup_case()

    def mc_fn(size, rep):
        return estimate_phi(model, tables, y0, size, np.random.default_rng(500 + rep)).phi_hat

    sizes = [64, 256, 1024]
    curve = error_curve(mc_fn, phi_exact, sizes, n_reps=100)
    slope = np.polyfit(np.log(sizes), np.log([curve[s] for s in sizes]), 1)[0]
    assert -0.65 < slope < -0.35
