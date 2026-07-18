"""H_Q — the diagonal cost Hamiltonian (plan Sec. 4.3) in two encodings.

H_Q = sum_omega H_q_omega (x) |xi_omega><xi_omega| (paper Eq. 12) is diagonal
in the computational basis, and separates per store: each store contributes a
diagonal on its (demand, recourse) qubits implementing the cost table
f_i(xi_i, z_i).  Only the recourse-budget constraint couples stores; variant
(a) folds it in as a penalty diagonal on the recourse register, variant (b)
removes it by encoding (see ``dqa``).

Encodings
---------
binary: z_i on log2(Z) qubits per store; per-store diagonals have L*Z
    entries; the penalty lambda*(sum_i z_i - y0)^+ is a diagonal on the whole
    recourse register.
unary (popcount): z_i = Hamming weight of Z-1 qubits per store; combined with
    a slack register this makes the budget an exact Hamming-weight symmetry
    for the XY mixer (paper Sec. 4.1).

``walsh_hadamard_coeffs`` gives the exact Z-product decomposition of any
diagonal (the form claimed in the plan: at most (log2 L + log2 Z)-local terms
per store, all commuting) — used for unit tests and Phase-5 gate accounting.
The simulation itself applies diagonals directly, which is gate-for-gate
equivalent and exact.
"""

from __future__ import annotations

import numpy as np

from .state_prep import demand_value_to_bins


def penalty_diagonal(n_stores: int, n_recourse: int, y0: int, lam: float) -> np.ndarray:
    """lambda * (sum_i z_i - y0)^+ indexed by the recourse register value v_z."""
    diag = np.zeros(n_recourse**n_stores)
    for v_z in range(diag.shape[0]):
        zs = demand_value_to_bins(v_z, n_stores, n_recourse)
        diag[v_z] = lam * max(sum(zs) - y0, 0)
    return diag


def default_penalty_weight(ql: float, qu: float) -> float:
    """lambda > qu - ql so no infeasible state can undercut a feasible one."""
    return 1.1 * (qu - ql) + 1.0


def binary_store_diagonal(table: np.ndarray) -> np.ndarray:
    """Per-store cost diagonal on (demand, recourse) qubits, binary encoding.

    Index convention: v = bin + L * z (demand qubits are the low bits within
    the store's block), matching a circuit where the gate is applied to
    [store demand qubits..., store recourse qubits...].
    """
    n_levels, n_recourse = table.shape
    return table.T.reshape(-1)  # [z, bin] row-major -> index bin + L*z


def unary_store_diagonal(table: np.ndarray, unary_bits: int) -> np.ndarray:
    """Per-store cost diagonal on (demand, unary recourse) qubits.

    The recourse level is the popcount of the store's ``unary_bits`` qubits;
    index convention v = bin + L * v_unary.
    """
    n_levels, n_recourse = table.shape
    if unary_bits != n_recourse - 1:
        raise ValueError(f"need {n_recourse - 1} unary bits for {n_recourse} levels")
    diag = np.empty(n_levels * 2**unary_bits)
    for v_u in range(2**unary_bits):
        z = bin(v_u).count("1")
        for b in range(n_levels):
            diag[b + n_levels * v_u] = table[b, z]
    return diag


def walsh_hadamard_coeffs(diag: np.ndarray) -> np.ndarray:
    """Exact Pauli-Z decomposition of a diagonal Hamiltonian.

    Returns c indexed by the Z-product bitmask s (bit j set = Z_j in the
    product, qubit 0 = LSB of the diagonal index):
        H = sum_s c[s] * prod_{j in s} Z_j,
    computed via the Walsh-Hadamard transform.  Roundtrip is exact.
    """
    n = int(np.log2(diag.shape[0]))
    if 2**n != diag.shape[0]:
        raise ValueError("diagonal length must be a power of two")
    c = diag.astype(float).copy()
    for j in range(n):
        c = c.reshape(-1, 2, 2**j)
        plus, minus = c[:, 0, :].copy(), c[:, 1, :].copy()
        c[:, 0, :], c[:, 1, :] = plus + minus, plus - minus
        c = c.reshape(-1)
    return c / diag.shape[0]


def z_locality(coeffs: np.ndarray, atol: float = 1e-12) -> int:
    """Largest Z-product weight with a non-negligible coefficient."""
    weights = [bin(s).count("1") for s in range(coeffs.shape[0]) if abs(coeffs[s]) > atol]
    return max(weights, default=0)
