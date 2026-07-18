"""Phase 1 — classical Monte Carlo baseline for the expected value function.

Samples demand scenarios from the latent-mixture model and solves the
recourse problem exactly per sample, giving the fair classical estimator whose
error decays as O(1/sqrt(M)).  This is the reference line the QAE convergence
curve (O(1/M)) is compared against.

Honesty note (plan Sec. 5, pitfall 8): at demo scale, exact enumeration
dominates both estimators; MC is a stand-in for the regime where enumeration
is infeasible.  The recourse solve per sample reuses the exact per-scenario
solver, i.e. the baseline gets exact recourse solutions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..demand_model import LatentMixtureDemand
from .exact import scenario_recourse


@dataclass(frozen=True)
class MCEstimate:
    """Monte Carlo estimate of phi(x) with its standard error."""

    phi_hat: float
    stderr: float
    n_samples: int


def estimate_phi(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    n_samples: int,
    rng: np.random.Generator,
) -> MCEstimate:
    """Estimate phi(x) from ``n_samples`` demand draws with exact recourse."""
    bins = model.sample(rng, n_samples)
    q, _ = scenario_recourse(tables, y0, bins)
    return MCEstimate(
        phi_hat=float(q.mean()),
        stderr=float(q.std(ddof=1) / np.sqrt(n_samples)) if n_samples > 1 else float("inf"),
        n_samples=n_samples,
    )


def error_curve(
    model: LatentMixtureDemand,
    tables: np.ndarray,
    y0: int,
    phi_exact: float,
    sample_sizes: list[int],
    n_reps: int,
    rng: np.random.Generator,
) -> dict[int, float]:
    """RMSE of the MC estimator vs sample count M — the 1/sqrt(M) reference.

    Returns ``{M: rmse}`` over ``n_reps`` independent replications each.
    """
    out: dict[int, float] = {}
    for m in sample_sizes:
        errs = [estimate_phi(model, tables, y0, m, rng).phi_hat - phi_exact for _ in range(n_reps)]
        out[m] = float(np.sqrt(np.mean(np.square(errs))))
    return out
