"""Estimation chain (plan Sec. 4.6): canonical QPE-QAE and IQAE.

Canonical QAE is implemented as an explicit QPE circuit over the Grover
operator, simulated on a statevector — this yields the EXACT outcome pmf of
the estimator (the paper's Fig. 4 sampled this distribution 10,000 times;
statevector simulation gives it in closed form).  IQAE wraps
qiskit-algorithms' IterativeAmplitudeEstimation (the practical, register-free
path; known bias caveats near certain amplitudes — pitfall 3 — are handled by
cross-checking against canonical QAE at checkpoints).

Monte Carlo reference: measuring the ancilla of the same wavefunction M times
is a Bernoulli(a) experiment, so the exact sampling distribution of the MC
estimator is Binomial(M, a)/M — no sampling needed for the comparison
histograms either.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation
from scipy.stats import binom

from .pipeline import PreparedProblem

_BASIS = ["u", "cx"]


def to_basis(circuit: QuantumCircuit, optimization_level: int = 0) -> QuantumCircuit:
    """Flatten a circuit to u/cx so Aer streams it without synthesis passes."""
    return transpile(circuit, basis_gates=_BASIS, optimization_level=optimization_level)


# --------------------------------------------------------------- canonical QAE
@dataclass(frozen=True)
class CanonicalQAEDistribution:
    """Exact outcome pmf of canonical QPE-QAE with m estimate qubits."""

    m: int
    probs: np.ndarray          # probability of measuring integer b, shape (2**m,)

    @property
    def a_grid(self) -> np.ndarray:
        """Estimate value sin^2(pi*b / 2**m) for each outcome b."""
        return np.sin(np.pi * np.arange(2**self.m) / 2**self.m) ** 2

    def estimate_pmf(self) -> dict[float, float]:
        """Collapse outcomes to distinct estimate values (b and 2**m - b agree)."""
        out: dict[float, float] = {}
        for a, p in zip(np.round(self.a_grid, 12), self.probs, strict=True):
            out[float(a)] = out.get(float(a), 0.0) + float(p)
        return out

    def mean_estimate(self) -> float:
        return float(self.probs @ self.a_grid)

    def rmse(self, a_true: float) -> float:
        return float(np.sqrt(self.probs @ (self.a_grid - a_true) ** 2))


def canonical_qae_pmf(
    a_circuit: QuantumCircuit, grover: QuantumCircuit, m: int
) -> CanonicalQAEDistribution:
    """Run the canonical QAE circuit (paper Fig. 2) exactly.

    H^m on the estimate register, A on the system, controlled Q^(2^j) from
    estimate qubit j, inverse QFT, then read the exact measurement pmf from
    the statevector.
    """
    n_sys = a_circuit.num_qubits
    est = QuantumRegister(m, "m")
    sys = QuantumRegister(n_sys, "sys")
    qc = QuantumCircuit(est, sys)
    qc.h(est)
    qc.compose(to_basis(a_circuit), qubits=sys[:], inplace=True)

    ctrl = QuantumCircuit(1 + n_sys)
    ctrl.append(grover.to_gate().control(1), range(1 + n_sys))
    ctrl = to_basis(ctrl)
    for j in range(m):
        for _ in range(2**j):
            qc.compose(ctrl, qubits=[est[j]] + sys[:], inplace=True)
    iqft = QuantumCircuit(m)
    iqft.append(QFTGate(m).inverse(), range(m))
    qc.compose(to_basis(iqft), qubits=est[:], inplace=True)

    sim = AerSimulator(method="statevector")
    qc.save_statevector()
    state = np.asarray(sim.run(qc).result().get_statevector())
    probs = Statevector(state).probabilities(list(range(m)))
    return CanonicalQAEDistribution(m=m, probs=np.asarray(probs))


def mc_estimator_pmf(a_true: float, shots: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact sampling pmf of the M-shot Monte Carlo estimate of a.

    Returns ``(a_values, probs)``: the estimator takes value k/shots with
    Binomial(shots, a) probability — the fair classical comparison at equal
    sample count (paper Fig. 4's 'MC' histograms).
    """
    k = np.arange(shots + 1)
    return k / shots, binom.pmf(k, shots, a_true)


# ------------------------------------------------------------------------ IQAE
class _BasisSampler:
    """Flatten IQAE's circuits (which contain an opaque Q gate) for Aer."""

    def __init__(self, inner):
        self._inner = inner

    def run(self, pubs, **kwargs):
        flat = [
            (to_basis(pub[0]), *pub[1:]) if isinstance(pub, tuple) else to_basis(pub)
            for pub in pubs
        ]
        return self._inner.run(flat, **kwargs)


@dataclass(frozen=True)
class IQAEOutcome:
    a_hat: float
    phi_hat: float
    confidence_interval: tuple[float, float]
    oracle_queries: int
    epsilon_target: float


def run_iqae(
    problem: PreparedProblem,
    epsilon_target: float,
    alpha: float = 0.05,
    shots: int = 100,
    seed: int | None = None,
) -> IQAEOutcome:
    """Iterative Amplitude Estimation of a (and hence phi) for one candidate.

    Circuits are pre-flattened to the u/cx basis so the Aer-backed sampler
    streams Q^k without re-synthesis at every round.
    """
    from qiskit_aer.primitives import SamplerV2 as AerSampler

    est_problem = EstimationProblem(
        state_preparation=to_basis(problem.a_circuit),
        grover_operator=to_basis(problem.grover),
        objective_qubits=[problem.objective_qubit],
    )
    sampler = _BasisSampler(
        AerSampler(
            default_shots=shots,
            seed=seed,
            options={"backend_options": {"method": "statevector"}},
        )
    )
    iqae = IterativeAmplitudeEstimation(
        epsilon_target=epsilon_target, alpha=alpha, sampler=sampler
    )
    res = iqae.estimate(est_problem)
    return IQAEOutcome(
        a_hat=float(res.estimation),
        phi_hat=problem.a_to_phi(float(res.estimation)),
        confidence_interval=tuple(problem.a_to_phi(v) for v in res.confidence_interval),
        oracle_queries=int(res.num_oracle_queries),
        epsilon_target=epsilon_target,
    )
