"""Oracle F — write the normalized second-stage cost into the ancilla (Sec. 4.5).

F_exact (paper Eq. 44): one RY(2 arcsin sqrt(qbar)) per GLOBAL basis state of
(xi, z), implemented as a single uniformly-controlled rotation (UCRY) over the
demand + recourse registers.  The arcsin composition across stores does NOT
add (paper's warning after Eq. 31), so the rotation must be global — this is
exact but exponentially expensive, used for validation only, never presented
as scalable (pitfall 5).

F_sin (paper Eq. 45 style, scalable, biased): per-STORE rotations whose
angles add across stores, relying on a small-angle linearization.  We use the
linearized-at-pi/4 form (Woerner-style) rather than the paper's bare
sin^2(sum) ~ (sum)^2: an initial RY(pi/2) offsets the ancilla so that
P(1) = sin^2(pi/4 + c*q) = 1/2 + sin(2*c*q)/2, which is LINEAR in q to first
order — the estimate targets E[q] directly instead of E[q^2].  The remaining
cubic bias -(2/3)c^3 E[q^3] is corrected classically to first order using
the estimate itself (plan Sec. 4.5: "correct the known small-angle bias
classically; report the residual").  Each store contributes one uniformly-
controlled RY over its own (demand, recourse) qubits — LOCAL, so the gate
count is linear in stores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate, UCRYGate

from .state_prep import demand_value_to_bins


def total_cost_grid(
    tables: np.ndarray, n_levels: int, n_recourse: int
) -> np.ndarray:
    """Total second-stage cost q(xi, z) for EVERY register combination.

    Returns shape (L**N, Z**N): entry [v_xi, v_z] is sum_i table_i(bin_i, z_i)
    with both integers decoded little-endian per store (store 0 = LSB),
    matching the circuit register convention.
    """
    n_stores = tables.shape[0]
    n_xi = n_levels**n_stores
    n_z = n_recourse**n_stores
    grid = np.zeros((n_xi, n_z))
    for v_xi in range(n_xi):
        bins = demand_value_to_bins(v_xi, n_stores, n_levels)
        for v_z in range(n_z):
            zs = demand_value_to_bins(v_z, n_stores, n_recourse)
            grid[v_xi, v_z] = sum(tables[i, bins[i], zs[i]] for i in range(n_stores))
    return grid


def f_exact_angles(
    tables: np.ndarray, ql: float, qu: float, n_levels: int, n_recourse: int
) -> np.ndarray:
    """UCRY angles 2*arcsin(sqrt(qbar)) indexed by v_xi + L**N * v_z.

    ``(ql, qu)`` are the per-candidate bounds of q over feasible states
    (paper Eq. 30).  Register combinations outside the feasible support can
    fall outside [ql, qu]; they carry zero amplitude in the Phase-2 pipeline
    (the writer only produces optimal recourse states), so their angles are
    clipped into the valid arcsin domain without affecting the estimate.
    """
    grid = total_cost_grid(tables, n_levels, n_recourse)
    qbar = np.clip((grid - ql) / (qu - ql), 0.0, 1.0)
    # angle index: demand qubits are listed first -> v_xi is the low part
    return 2.0 * np.arcsin(np.sqrt(qbar)).T.reshape(-1)  # [v_z, v_xi] -> flat


def f_exact_gate(
    tables: np.ndarray, ql: float, qu: float, n_levels: int, n_recourse: int
) -> UCRYGate:
    """F_exact as a uniformly-controlled RY on [ancilla, demand..., recourse...].

    Append with qubits ``[ancilla] + demand_qubits + recourse_qubits``: the
    first listed control qubit is the least significant bit of the angle
    index, so demand forms the low bits and recourse the high bits, matching
    :func:`f_exact_angles`.
    """
    gate = UCRYGate(list(f_exact_angles(tables, ql, qu, n_levels, n_recourse)))
    gate.label = "F_exact"
    return gate


def f_threshold_gate(
    tables: np.ndarray, thresh: float, n_levels: int, n_recourse: int
) -> UCRYGate:
    """F_thresh: flip the ancilla exactly when the total cost q(xi, z) >= thresh.

    The indicator-valued special case of F_exact — qbar = 1[q >= thresh], so
    every UCRY angle is 0 or pi and the ancilla-|1> amplitude of the prepared
    state is the tail probability P(q >= thresh) directly (ql = 0, qu = 1;
    a_to_phi is the identity).  This is the quantum-risk-analysis estimand:
    the amplitude IS the probability, no cost normalization involved.  Same
    qubit ordering as :func:`f_exact_gate`.
    """
    grid = total_cost_grid(tables, n_levels, n_recourse)
    angles = np.pi * (grid >= thresh).T.reshape(-1)   # [v_z, v_xi] -> flat
    gate = UCRYGate(list(angles))
    gate.label = "F_thresh"
    return gate


# ----------------------------------------------------------------------- F_sin
@dataclass(frozen=True)
class SinOracle:
    """Calibration of the linearized F_sin oracle.

    P(ancilla=1) on a basis state with total second-stage cost q is
    sin^2(pi/4 + c*q); over the prepared state, a = 1/2 + E[sin(2*c*q)]/2.
    ``invert`` maps an estimate of a back to phi_hat.
    """

    c: float                   # cost-to-angle scale
    q_max: float               # max total cost used for calibration

    def a_of_q(self, q: np.ndarray | float) -> np.ndarray | float:
        return np.sin(np.pi / 4 + self.c * np.asarray(q)) ** 2

    def invert(self, a: float) -> tuple[float, float]:
        """(phi_raw, phi_corrected) from an amplitude estimate.

        raw: first-order linear inversion (a - 1/2)/c.
        corrected: adds the analytic cubic term (2/3) c^2 E[q^3] with
        E[q^3] ~ phi_raw^3 (self-consistent first order); the residual
        depends on higher moments and is reported by the experiments.
        """
        phi_raw = (a - 0.5) / self.c
        return phi_raw, phi_raw + (2.0 / 3.0) * self.c**2 * phi_raw**3


def sin_oracle_calibration(q_max: float, angle_budget: float = 0.5) -> SinOracle:
    """Choose c so the maximal total rotation angle c*q_max = angle_budget.

    pi/4 + angle_budget must stay below pi/2 so the a(q) map is monotone;
    smaller budgets mean less cubic bias but a weaker signal (a - 1/2 =
    c*phi shrinks with c), i.e. tighter QAE precision needed per unit of
    phi precision — the calibration trade-off the plan asks us to report.
    """
    if not 0 < angle_budget < np.pi / 4:
        raise ValueError("angle_budget must lie in (0, pi/4)")
    return SinOracle(c=angle_budget / q_max, q_max=q_max)


def f_sin_circuit(
    store_diagonals: list[np.ndarray],
    store_qubit_blocks: list[list[int]],
    n_qubits: int,
    ancilla: int,
    oracle: SinOracle,
) -> QuantumCircuit:
    """F_sin on a full register: offset RY(pi/2) + one UCRY per store.

    ``store_diagonals[i]`` holds store i's cost for every value of its qubit
    block (index little-endian over ``store_qubit_blocks[i]``, demand bits
    first — the encoding-specific tables from ``hamiltonian``).  Angles add
    across stores because all rotations target the same ancilla.
    """
    qc = QuantumCircuit(n_qubits, name="F_sin")
    qc.append(RYGate(np.pi / 2), [ancilla])
    for diag, block in zip(store_diagonals, store_qubit_blocks, strict=True):
        if len(diag) != 2 ** len(block):
            raise ValueError("diagonal size does not match qubit block")
        qc.append(UCRYGate(list(2.0 * oracle.c * diag)), [ancilla, *block])
    return qc
