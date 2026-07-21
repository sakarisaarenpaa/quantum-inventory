"""Phase 7: depth-capped maximum-likelihood amplitude estimation.

MLAE (Suzuki et al., arXiv:1904.10246) with an exponential Grover-power
schedule truncated at k_max, and a likelihood built on the calibrated
damped-oscillation law from :mod:`noise` — the noise-aware estimator whose
error interpolates between M^-1/2 (k_max = 0, ancilla Monte Carlo) and the
noiseless M^-1 regime.  qiskit-algorithms' IterativeAmplitudeEstimation
exposes no power cap, so the depth-capped loop is implemented here directly;
:func:`~.estimators.run_iqae` remains the noiseless anchor.

Fair accounting as in Phases 2/5/6: ``oracle_queries`` counts applications
of A, so the round at power k costs shots * (2k + 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit_aer import AerSimulator

from .noise import damped_p, grover_power_circuit
from .pipeline import PreparedProblem


def mlae_schedule(k_max: int) -> list[int]:
    """Exponential Grover-power schedule {0, 1, 2, 4, ...} capped at k_max."""
    if k_max < 0:
        raise ValueError("k_max must be non-negative")
    sched = [0]
    k = 1
    while k <= k_max:
        sched.append(k)
        k *= 2
    if sched[-1] != k_max and k_max > 0:
        sched.append(k_max)
    return sched


def max_grover_power(lam: float, c: float = 1.0) -> int:
    """Largest useful power under damping lam: total damping <= c per circuit.

    k_max = max(0, floor((c / lam - 1) / 2)); beyond it the oscillation
    amplitude e^{-lam(2k+1)} is spent and extra depth buys ~nothing.
    """
    if lam <= 0:
        raise ValueError("lam must be positive; pass an explicit k_max when noiseless")
    return max(0, int((c / lam - 1.0) / 2.0))


MIN_SHOTS_PER_ROUND = 100


def budget_schedule(
    m_budget: int,
    lam: float = 0.0,
    k_cap: int = 512,
    min_shots: int = MIN_SHOTS_PER_ROUND,
) -> tuple[int, int]:
    """Pick (k_max, shots) spending ~m_budget queries.

    Two caps compose: the noise cap max_grover_power(lam), and a
    mode-hopping guard that walks k_max down until every round keeps at
    least min_shots — measured at the a ~ 0.013 tail amplitude, ~2% of
    replications hop likelihood modes at 20 shots/round and dominate the
    RMSE, while none do at >= 100.
    """
    k = max_grover_power(lam) if lam > 0 else k_cap
    k = min(k, k_cap)
    while k > 0:
        per_pass = sum(2 * j + 1 for j in mlae_schedule(k))
        if m_budget // per_pass >= min_shots:
            break
        k //= 2
    per_pass = sum(2 * j + 1 for j in mlae_schedule(k))
    return k, max(1, int(m_budget // per_pass))


def _grid(n_grid: int) -> tuple[np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, np.pi / 2, n_grid)
    return theta, np.sin(theta) ** 2


def _refine(theta: np.ndarray, ll: np.ndarray) -> float:
    """Parabolic refinement of the grid argmax; returns a = sin^2(theta*)."""
    i = int(np.argmax(ll))
    if 0 < i < len(theta) - 1:
        denom = ll[i - 1] - 2.0 * ll[i] + ll[i + 1]
        if denom < 0:
            off = 0.5 * (ll[i - 1] - ll[i + 1]) / denom
            th = theta[i] + off * (theta[1] - theta[0])
            return float(np.sin(th) ** 2)
    return float(np.sin(theta[i]) ** 2)


def mlae_mle(
    counts: list[tuple[int, int, int]],
    lam: float = 0.0,
    floor: float = 0.5,
    n_grid: int = 100_000,
) -> float:
    """MLE of a from per-round counts [(k, n_ones, shots), ...].

    The per-round success probability is the damped law damped_p(k, a, lam,
    floor); lam = 0 recovers plain MLAE.  Dense theta-grid search (the grid
    must resolve theta ~ 0.115 rad for the a ~ 0.013 tail amplitude) plus
    parabolic refinement.
    """
    theta, a = _grid(n_grid)
    ll = np.zeros_like(theta)
    for k, n_ones, shots in counts:
        p = np.clip(damped_p(k, a, lam, floor), 1e-12, 1.0 - 1e-12)
        ll += n_ones * np.log(p) + (shots - n_ones) * np.log1p(-p)
    return _refine(theta, ll)


@dataclass(frozen=True)
class MLAEOutcome:
    a_hat: float
    oracle_queries: int       # sum over rounds of shots * (2k + 1)
    k_max: int
    shots_per_k: int


def run_mlae(
    problem: PreparedProblem,
    k_max: int,
    shots: int = 100,
    p2: float = 0.0,
    lam: float = 0.0,
    floor: float = 0.5,
    seed: int | None = None,
) -> MLAEOutcome:
    """Depth-capped MLAE on the (optionally noisy) simulator.

    One Bernoulli draw per noise trajectory (a physical shot = one
    trajectory measured once), sampled from the per-trajectory ancilla
    probabilities of the calibration-verified pershot path — Aer's own
    measured counts are NOT seed-faithful for noisy circuits at >= 14
    qubits (gate fusion collapses the sampling to one realization; observed
    identical counts across seeds on the baseline chain).  lam and floor
    are the CALIBRATED damping constants fed to the likelihood, not fitted.
    """
    from .noise import trajectory_probabilities

    rng = np.random.default_rng(seed)
    sim = AerSimulator(method="statevector")
    counts: list[tuple[int, int, int]] = []
    for k in mlae_schedule(k_max):
        if p2 > 0:
            p1s = trajectory_probabilities(
                problem, k, p2, shots,
                seed=None if seed is None else seed + 977 * k,
            )
            n_ones = int(rng.binomial(1, p1s).sum())
        else:
            qc = grover_power_circuit(problem, k, pershot=False)
            p1 = float(sim.run(qc, shots=1).result().data(0)["probabilities"][1])
            n_ones = int(rng.binomial(shots, p1))
        counts.append((k, n_ones, shots))
    return MLAEOutcome(
        a_hat=mlae_mle(counts, lam=lam, floor=floor),
        oracle_queries=int(sum(shots * (2 * k + 1) for k, _, _ in counts)),
        k_max=k_max,
        shots_per_k=shots,
    )


def synthetic_mlae_errors(
    a_true: float,
    lam: float,
    k_max: int,
    shots: int,
    n_reps: int,
    seed: int,
    floor: float = 0.5,
    n_grid: int = 100_000,
) -> tuple[int, np.ndarray]:
    """(oracle_queries, errors[n_reps]) of MLAE under the analytic damped law.

    Counts are binomial draws from damped_p and the MLE uses the same (lam,
    floor) — the calibrated-model sweep engine that replaces circuit
    simulation across the (p2, budget) grid.  Per-round log-p grids are
    precomputed once, so each replication is a matrix-vector product.
    """
    rng = np.random.default_rng(seed)
    sched = mlae_schedule(k_max)
    theta, a = _grid(n_grid)
    logp, log1mp, ps = [], [], []
    for k in sched:
        p = np.clip(damped_p(k, a, lam, floor), 1e-12, 1.0 - 1e-12)
        logp.append(np.log(p))
        log1mp.append(np.log1p(-p))
        ps.append(float(damped_p(k, a_true, lam, floor)))
    logp_m = np.asarray(logp)
    log1mp_m = np.asarray(log1mp)
    queries = int(sum(shots * (2 * k + 1) for k in sched))
    errors = np.empty(n_reps)
    for r in range(n_reps):
        n_ones = rng.binomial(shots, ps)
        ll = n_ones @ logp_m + (shots - n_ones) @ log1mp_m
        errors[r] = _refine(theta, ll) - a_true
    return queries, errors
