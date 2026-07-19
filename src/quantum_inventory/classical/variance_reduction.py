"""Phase 5 — variance-reduced classical estimators of the expected value function.

Strengthened classical opponents for the QAE convergence comparison: plain MC
(Phase 1) is the weakest fair baseline, so this module adds

  - antithetic variates: pair each uniform vector u with 1-u through the
    inverse-CDF map ``LatentMixtureDemand.bins_from_uniforms`` (negative
    coupling across the severity-ordered latent states),
  - control variates: the separable no-recourse cost C(xi) = sum_i f_i(b_i, 0)
    whose expectation is exact from per-store marginals,
  - randomized quasi-Monte Carlo: scrambled Sobol points on the
    (1 + N)-dimensional uniform cube, optionally combined with the control
    variate.

All estimators keep the recourse solve exact per sample (like Phase 1) and the
fair oracle-call accounting: one demand sample = one oracle call; antithetic
``n_samples`` counts total draws (M/2 pairs); the control expectation is
analytic, so no pilot samples are spent.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import qmc

from ..demand_model import LatentMixtureDemand
from .exact import recourse_cost_dp, scenario_recourse
from .monte_carlo import MCEstimate

_VAR_TINY = 1e-12


def control_values(tables: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """No-recourse control C(xi) = sum_i tables[i, b_i, 0], shape (M,).

    Each store's shortage/markdown cost at its pushed stock with z_i = 0 (no
    dispatch charge, no expedited units).  Separable across stores, an upper
    bound on Q(x, xi) (z = 0 is always feasible), and strongly correlated
    with it — a good control by construction.
    """
    n_stores = tables.shape[0]
    return tables[np.arange(n_stores), bins, 0].sum(axis=1)


def control_mean(model: LatentMixtureDemand, tables: np.ndarray) -> float:
    """Exact E[C] = sum_i marginal_i @ tables[i, :, 0].

    The censored-tail correction is already baked into the cost tables
    (each cell stores E[cost | bin]), so no extra tail handling is needed.
    """
    return float(
        sum(model.marginal(i) @ tables[i, :, 0] for i in range(model.n_stores))
    )


def _cv_adjust(q: np.ndarray, c: np.ndarray, mu_c: float) -> tuple[float, float]:
    """Control-variate adjustment: returns (phi_hat, stderr).

    beta = Cov(q, c)/Var(c) is the same-sample plug-in; its O(1/M) bias is
    negligible against the O(1/sqrt(M)) statistical error being measured
    (Lavenberg-Welch), and burning pilot samples would distort the fair
    oracle-call x-axis.  Degenerate controls (Var(c) ~ 0) fall back to
    beta = 0, i.e. plain MC.
    """
    var_c = float(np.var(c, ddof=1)) if len(c) > 1 else 0.0
    beta = float(np.cov(q, c, ddof=1)[0, 1] / var_c) if var_c > _VAR_TINY else 0.0
    resid = q - beta * (c - mu_c)
    phi_hat = float(resid.mean())
    stderr = float(resid.std(ddof=2) / np.sqrt(len(q))) if len(q) > 2 else float("inf")
    return phi_hat, stderr


def estimate_phi_antithetic(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    n_samples: int,
    rng: np.random.Generator,
) -> MCEstimate:
    """Antithetic estimate of phi(x) from ``n_samples`` total demand draws.

    Draws M/2 uniform vectors u on [0,1)^(1+N) and evaluates both u and 1-u
    through ``bins_from_uniforms``, so ``n_samples`` (must be even) counts
    every recourse solve.  The pairing flips the latent state across the
    severity ordering (quiet <-> promo), negatively coupling the pair costs.
    """
    if n_samples % 2 != 0:
        raise ValueError(f"antithetic estimator needs even n_samples, got {n_samples}")
    n_pairs = n_samples // 2
    u = rng.random((n_pairs, 1 + model.n_stores))
    bins = model.bins_from_uniforms(np.vstack([u, 1.0 - u]))
    q, _ = scenario_recourse(tables, y0, bins)
    pair_means = 0.5 * (q[:n_pairs] + q[n_pairs:])
    return MCEstimate(
        phi_hat=float(pair_means.mean()),
        stderr=float(pair_means.std(ddof=1) / np.sqrt(n_pairs)) if n_pairs > 1 else float("inf"),
        n_samples=n_samples,
    )


def estimate_phi_control_variate(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    n_samples: int,
    rng: np.random.Generator,
) -> MCEstimate:
    """Control-variate estimate: phi_hat = mean(q) - beta * (mean(c) - E[C])."""
    bins = model.sample(rng, n_samples)
    q, _ = scenario_recourse(tables, y0, bins)
    c = control_values(tables, bins)
    phi_hat, stderr = _cv_adjust(q, c, control_mean(model, tables))
    return MCEstimate(phi_hat=phi_hat, stderr=stderr, n_samples=n_samples)


def estimate_phi_rqmc(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    n_samples: int,
    seed: int,
    control_variate: bool = False,
) -> MCEstimate:
    """Randomized-QMC estimate from one scrambled Sobol point set.

    ``n_samples`` must be a power of two (Sobol balance).  ``stderr`` is NaN:
    a single scrambling has no internal i.i.d. error estimate — measure RMSE
    across independent scramble seeds instead (see ``error_curve``).  With
    ``control_variate=True`` the same-sample beta regression is applied on
    the RQMC points.
    """
    m = int(n_samples).bit_length() - 1
    if n_samples < 1 or 2**m != n_samples:
        raise ValueError(f"RQMC estimator needs a power-of-two n_samples, got {n_samples}")
    sob = qmc.Sobol(d=1 + model.n_stores, scramble=True, seed=seed)
    bins = model.bins_from_uniforms(sob.random_base2(m))
    q, _ = scenario_recourse(tables, y0, bins)
    if control_variate:
        c = control_values(tables, bins)
        phi_hat, _ = _cv_adjust(q, c, control_mean(model, tables))
    else:
        phi_hat = float(q.mean())
    return MCEstimate(phi_hat=phi_hat, stderr=float("nan"), n_samples=n_samples)


def estimate_tail_mc(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    thresh: float,
    n_samples: int,
    rng: np.random.Generator,
) -> MCEstimate:
    """Plain MC estimate of the tail probability P(Q(x, xi) >= thresh).

    Indicator-valued integrand (DP recourse per sample): the Phase-6 estimand
    on which smooth-integrand variance reduction collapses.
    """
    bins = model.sample(rng, n_samples)
    hits = recourse_cost_dp(tables, y0, bins) >= thresh
    p_hat = float(hits.mean())
    return MCEstimate(
        phi_hat=p_hat,
        stderr=float(np.sqrt(p_hat * (1.0 - p_hat) / n_samples)) if n_samples > 1 else float("inf"),
        n_samples=n_samples,
    )


def estimate_tail_rqmc(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    thresh: float,
    n_samples: int,
    seed: int,
) -> MCEstimate:
    """Randomized-QMC estimate of P(Q >= thresh) from one scrambled Sobol set.

    Same conventions as :func:`estimate_phi_rqmc` (power-of-two n_samples,
    stderr = NaN, RMSE across scramble seeds).
    """
    m = int(n_samples).bit_length() - 1
    if n_samples < 1 or 2**m != n_samples:
        raise ValueError(f"RQMC estimator needs a power-of-two n_samples, got {n_samples}")
    sob = qmc.Sobol(d=1 + model.n_stores, scramble=True, seed=seed)
    bins = model.bins_from_uniforms(sob.random_base2(m))
    hits = recourse_cost_dp(tables, y0, bins) >= thresh
    return MCEstimate(phi_hat=float(hits.mean()), stderr=float("nan"), n_samples=n_samples)


def error_curve(
    estimate_fn: Callable[[int, int], float],
    phi_exact: float,
    sample_sizes: list[int],
    n_reps: int,
) -> dict[int, float]:
    """RMSE vs sample count for any estimator, ``{M: rmse}``.

    Generic version of ``monte_carlo.error_curve``: ``estimate_fn(m, rep)``
    returns phi_hat for sample size ``m`` and replication index ``rep``.  The
    caller decides replication semantics — independently seeded RNG streams
    for MC-family estimators, independent scramble seeds for RQMC — so every
    series' RMSE is measured under the identical protocol.
    """
    out: dict[int, float] = {}
    for m in sample_sizes:
        errs = [estimate_fn(m, rep) - phi_exact for rep in range(n_reps)]
        out[m] = float(np.sqrt(np.mean(np.square(errs))))
    return out
