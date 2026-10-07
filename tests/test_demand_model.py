"""Latent-mixture demand model: pmf exactness, rho knob, sampler."""

import numpy as np
import pytest

from quantum_inventory.config import load_instance
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution

TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))
WEIGHTS = np.array([0.35, 0.35, 0.20, 0.10])
STATE_PMFS = np.array(
    [
        [0.75, 0.20, 0.05, 0.00],
        [0.45, 0.30, 0.20, 0.05],
        [0.20, 0.35, 0.30, 0.15],
        [0.05, 0.15, 0.30, 0.50],
    ]
)


def make_model(rho: float, n_stores: int = 3) -> LatentMixtureDemand:
    return LatentMixtureDemand.from_states(WEIGHTS, STATE_PMFS, TAIL, n_stores, rho)


def test_joint_pmf_is_a_distribution():
    joint = make_model(0.7).joint_pmf()
    assert joint.shape == (4, 4, 4)
    assert (joint >= 0).all()
    assert joint.sum() == pytest.approx(1.0, abs=1e-12)


def test_joint_pmf_matches_analytic_mixture_formula():
    model = make_model(0.6)
    joint = model.joint_pmf()
    for idx in np.ndindex(joint.shape):
        expected = sum(
            model.weights[k]
            * np.prod([model.cond_pmfs[k, i, b] for i, b in enumerate(idx)])
            for k in range(model.n_states)
        )
        assert joint[idx] == pytest.approx(expected, abs=1e-12)


def test_rho_zero_gives_independence():
    model = make_model(0.0)
    joint = model.joint_pmf()
    marginals = [model.marginal(i) for i in range(model.n_stores)]
    outer = np.multiply.outer(np.multiply.outer(marginals[0], marginals[1]), marginals[2])
    np.testing.assert_allclose(joint, outer, atol=1e-12)


def test_marginals_invariant_in_rho():
    base = make_model(0.0).marginal(0)
    for rho in (0.25, 0.5, 0.75, 1.0):
        for i in range(3):
            np.testing.assert_allclose(make_model(rho).marginal(i), base, atol=1e-12)


def test_correlation_increases_with_rho():
    corrs = [make_model(rho).pairwise_correlation() for rho in (0.0, 0.3, 0.6, 1.0)]
    assert corrs[0] == pytest.approx(0.0, abs=1e-12)
    assert all(a < b for a, b in zip(corrs, corrs[1:], strict=False))
    assert corrs[-1] <= 1.0


def test_true_marginal_pmf_consistent_with_bins():
    model = make_model(0.5)
    true_pmf = model.true_marginal_pmf(0)
    binned = model.marginal(0)
    assert true_pmf.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(true_pmf[:3], binned[:3], atol=1e-12)
    assert true_pmf[3:].sum() == pytest.approx(binned[3], abs=1e-12)


def test_sampler_matches_joint_pmf():
    model = make_model(0.8)
    rng = np.random.default_rng(7)
    samples = model.sample(rng, 200_000)
    joint = model.joint_pmf()
    counts = np.zeros_like(joint)
    for row in samples:
        counts[tuple(row)] += 1
    np.testing.assert_allclose(counts / len(samples), joint, atol=5e-3)


def test_config_loads_baseline_instance():
    inst = load_instance("baseline")
    assert inst.model.n_stores == 3
    assert inst.model.n_levels == 4
    assert inst.total_stock == 6
    joint = inst.model.joint_pmf()
    assert joint.sum() == pytest.approx(1.0, abs=1e-12)
    # rho override must change correlation but not marginals
    lo = load_instance("baseline", rho=0.0)
    hi = load_instance("baseline", rho=1.0)
    assert lo.model.pairwise_correlation() < hi.model.pairwise_correlation()
    np.testing.assert_allclose(lo.model.marginal(0), hi.model.marginal(0), atol=1e-12)


def test_sample_clamps_when_cdf_rounds_below_one():
    """A pmf whose cumsum ends at 1 - 3e-16 must not yield the phantom bin L.

    rng.random() can return values up to 1 - 2**-53, which exceeds such a
    cdf; without the clamp the draw indexes one past the last cost-table row.
    """

    class MaxUniform:
        def __init__(self, inner):
            self._inner = inner

        def choice(self, *args, **kwargs):
            return self._inner.choice(*args, **kwargs)

        def random(self, shape):
            return np.full(shape, np.nextafter(1.0, 0.0))

    pmf = np.array([0.1, 0.2, 0.3, 0.4 - 3e-16])
    model = LatentMixtureDemand(
        weights=np.array([1.0]), cond_pmfs=pmf[None, None, :], tail=TAIL
    )
    assert np.cumsum(pmf)[-1] < np.nextafter(1.0, 0.0)
    bins = model.sample(MaxUniform(np.random.default_rng(0)), 5)
    assert bins.max() == model.n_levels - 1
