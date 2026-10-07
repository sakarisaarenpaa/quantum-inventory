"""Phase 7: depolarizing noise on the tail-risk Grover chain.

Gate-local CX depolarizing damps the Grover oscillation toward the fully
mixed ancilla marginal,

    p(k) = b + (sin^2((2k+1) theta) - b) exp(-lam (2k+1)),  theta = arcsin sqrt(a),

with one damping unit per application of A (so A Q^k costs 2k+1 units) and
lam ~ alpha * p2 * CX-per-unit (Tanaka et al., arXiv:2006.16223 style).  The
law is calibrated exactly by density-matrix simulation at debug_small scale,
endorsed by statevector trajectories on the 15-qubit baseline, and the
analytic model then drives the estimator-error sweeps — a density matrix at
baseline scale (2^30 elements) is infeasible.

Noise is restricted to cx gates (no 1q error, no readout): cx dominates the
transpiled counts, and extra channels would only rescale the fitted alpha
while muddying the lam ~ alpha * p2 * CX interpretation.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from scipy.optimize import curve_fit

from .estimators import to_basis
from .pipeline import PreparedProblem

# Above this, density-matrix simulation is slower/larger than trajectory
# sampling for the circuit depths in play (2^(2n) elements vs 2^n per shot).
DENSITY_MATRIX_MAX_QUBITS = 10


def cx_depolarizing_model(p2: float) -> NoiseModel:
    """Two-qubit depolarizing noise at rate p2 on every cx; u gates ideal."""
    noise = NoiseModel(basis_gates=["u", "cx"])
    noise.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return noise


# One basis-transpiled (A, Q) pair per live PreparedProblem: transpiling the
# baseline Q takes seconds, and every k in a level sweep reuses it.  Entries
# are dropped when their problem is garbage-collected (PreparedProblem holds
# ndarrays/circuits, so it is unhashable and cannot key a WeakKeyDictionary).
_basis_cache: dict[int, tuple[QuantumCircuit, QuantumCircuit]] = {}


def basis_pair(problem: PreparedProblem) -> tuple[QuantumCircuit, QuantumCircuit]:
    """(A, Q) transpiled to the u/cx basis, cached for the problem's lifetime."""
    key = id(problem)
    if key not in _basis_cache:
        _basis_cache[key] = (to_basis(problem.a_circuit), to_basis(problem.grover))
        weakref.finalize(problem, _basis_cache.pop, key, None)
    return _basis_cache[key]


def grover_power_circuit(
    problem: PreparedProblem, k: int, pershot: bool = False
) -> QuantumCircuit:
    """A Q^k in the u/cx basis, saving the ancilla marginal probabilities."""
    a_basis, q_basis = basis_pair(problem)
    qc = QuantumCircuit(problem.n_system_qubits)
    qc.compose(a_basis, inplace=True)
    for _ in range(k):
        qc.compose(q_basis, inplace=True)
    qc.save_probabilities(qubits=[problem.objective_qubit], pershot=pershot)
    return qc


@dataclass(frozen=True)
class GroverLevelPoint:
    """Measured ancilla-|1> probability after A Q^k under noise."""

    k: int
    p1: float
    stderr: float     # 0.0 for the exact density-matrix method
    shots: int        # trajectories averaged (0 for density matrix)


def trajectory_probabilities(
    problem: PreparedProblem, k: int, p2: float, shots: int, seed: int | None = None
) -> np.ndarray:
    """Per-trajectory ancilla-|1> probabilities of A Q^k under cx noise.

    Each statevector trajectory samples one Kraus realization; its saved
    probability is exact conditional on that realization.  This is the
    seed-faithful primitive both calibration and the noisy estimator build
    on (Aer's measured counts are NOT seed-faithful for noisy circuits at
    >= 14 qubits — gate fusion collapses sampling to one realization).
    """
    sim = AerSimulator(
        method="statevector",
        noise_model=cx_depolarizing_model(p2) if p2 > 0 else None,
        seed_simulator=seed,
    )
    qc = grover_power_circuit(problem, k, pershot=True)
    per = np.asarray(sim.run(qc, shots=shots).result().data(0)["probabilities"])
    return per[:, 1]


def measure_grover_levels(
    problem: PreparedProblem,
    ks: list[int],
    p2: float,
    shots: int = 100,
    seed: int | None = None,
    method: str = "auto",
) -> list[GroverLevelPoint]:
    """P(ancilla=1) after A Q^k for each k, under cx depolarizing at p2.

    Density matrix (small problems) is exact per point; the statevector
    method Monte-Carlo samples noise trajectories, and each trajectory's
    saved probability is an exact conditional — averaging those converges
    far faster than Bernoulli-sampling a small amplitude.
    """
    if method == "auto":
        method = (
            "density_matrix"
            if problem.n_system_qubits <= DENSITY_MATRIX_MAX_QUBITS
            else "statevector"
        )
    points: list[GroverLevelPoint] = []
    for k in ks:
        if method == "density_matrix":
            noise = cx_depolarizing_model(p2) if p2 > 0 else None
            sim = AerSimulator(method=method, noise_model=noise, seed_simulator=seed)
            qc = grover_power_circuit(problem, k, pershot=False)
            probs = np.asarray(sim.run(qc, shots=1).result().data(0)["probabilities"])
            points.append(GroverLevelPoint(k=k, p1=float(probs[1]), stderr=0.0, shots=0))
        else:
            p1s = trajectory_probabilities(problem, k, p2, shots, seed=seed)
            stderr = float(p1s.std(ddof=1) / np.sqrt(shots)) if shots > 1 else 0.0
            points.append(
                GroverLevelPoint(k=k, p1=float(p1s.mean()), stderr=stderr, shots=shots)
            )
    return points


def damped_p(
    k: float | np.ndarray, a: float, lam: float, floor: float = 0.5
) -> float | np.ndarray:
    """Damped Grover oscillation: P(ancilla=1) after A Q^k with damping lam."""
    theta = np.arcsin(np.sqrt(a))
    m = 2.0 * np.asarray(k, dtype=float) + 1.0
    return floor + (np.sin(m * theta) ** 2 - floor) * np.exp(-lam * m)


@dataclass(frozen=True)
class DampingFit:
    lam: float
    floor: float
    lam_stderr: float
    max_abs_residual: float   # model-adequacy report; tests bound it


def fit_damping(
    points: list[GroverLevelPoint],
    a_exact: float,
    model_sigma: float = 0.02,
    k_max: int | None = None,
) -> DampingFit:
    """Fit (lam, floor) of the damped-oscillation law to measured levels.

    The floor is a fitted effective constant, circuit-specific: ~0.58 on
    debug_small but ~0.30 on the 15-qubit baseline chain (error branches
    re-converge to a k-dependent marginal; a single b captures the k-range
    the estimator actually uses).  Because the law is an EFFECTIVE model
    with ~model_sigma absolute accuracy, trajectory stderrs are floored at
    model_sigma before weighting — otherwise a near-exact point (e.g. k=0,
    stderr ~ 4e-4) dominates the fit precisely where the single-floor
    approximation is weakest and drags lam to zero.  Exact density-matrix
    points (stderr 0) keep uniform weights.

    ``k_max`` restricts the fit to k <= k_max.  This matters when the fit
    feeds an estimator LIKELIHOOD rather than a rate claim: the law is
    effective, and a global fit buys accuracy at high k (where the
    oscillation is dead and carries no information) at the cost of the low-k
    range a depth-capped estimator actually samples.  Measured on the
    15-qubit chain at p2 = 1e-5, the global fit overpredicts p by
    +0.02..+0.08 for k <= 4 and biases a_hat low by ~6e-3 at a ~ 0.013;
    restricting to k <= 4 cuts the max residual there from 0.076 to 0.011.
    """
    if k_max is not None:
        points = [pt for pt in points if pt.k <= k_max]
        if len(points) < 3:
            raise ValueError(f"need >= 3 points with k <= {k_max}, got {len(points)}")
    ks = np.asarray([pt.k for pt in points], dtype=float)
    p1 = np.asarray([pt.p1 for pt in points], dtype=float)
    stderr = np.asarray([pt.stderr for pt in points], dtype=float)
    sigma = np.sqrt(stderr**2 + model_sigma**2) if np.all(stderr > 0) else None

    def model(k: np.ndarray, lam: float, floor: float) -> np.ndarray:
        return damped_p(k, a_exact, lam, floor)

    lam_grid = np.geomspace(1e-6, 5.0, 200)
    floor_grid = np.linspace(0.05, 0.65, 7)
    sse = [
        (float(np.sum((model(ks, g, b) - p1) ** 2)), g, b)
        for g in lam_grid
        for b in floor_grid
    ]
    _, lam0, floor0 = min(sse)
    popt, pcov = curve_fit(
        model,
        ks,
        p1,
        p0=(lam0, floor0),
        sigma=sigma,
        absolute_sigma=sigma is not None,
        bounds=([0.0, 0.0], [np.inf, 0.7]),
        maxfev=10_000,
    )
    resid = model(ks, *popt) - p1
    return DampingFit(
        lam=float(popt[0]),
        floor=float(popt[1]),
        lam_stderr=float(np.sqrt(pcov[0, 0])),
        max_abs_residual=float(np.max(np.abs(resid))),
    )
