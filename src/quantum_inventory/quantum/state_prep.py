"""V_xi — correlated demand state preparation (plan Sec. 4.1).

The structured loader that is this project's main novel piece relative to the
paper (which assumes i.i.d. uniform |+>^n_xi):

    V_xi = [latent loader: sum_k sqrt(q_k) |k>]  then
           [for each store i: loader of sqrt(p(. | k)) on store i's demand
            qubits, controlled on the latent register being |k>]

Cost is N * K conditional small loaders — LINEAR in stores, never touching
the L**N joint scenario space.  The latent register stays entangled and
unmeasured; the demand-register marginal is the exact joint pmf, and the
Grover reflections act on the full system, so QAE is unaffected (pitfall 6,
verified by test_phase2_convergence).

Register convention (little-endian, store 0 first): each store uses
log2(L) qubits; store i's bin is ``(v >> bits*i) & (L-1)`` when the demand
register is read as the integer ``v``.  The latent register sits after the
demand qubits.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Operator

from ..demand_model import LatentMixtureDemand


def _n_bits(cardinality: int, what: str) -> int:
    bits = int(np.log2(cardinality))
    if 2**bits != cardinality:
        raise ValueError(f"{what} cardinality {cardinality} is not a power of two")
    return bits


def n_latent_qubits(model: LatentMixtureDemand) -> int:
    """Qubits for the latent register (0 if there is a single state)."""
    return int(np.ceil(np.log2(model.n_states))) if model.n_states > 1 else 0


def _loader_gate(pmf: np.ndarray, label: str) -> UnitaryGate:
    """Exact amplitude loader |0..0> -> sum_b sqrt(pmf[b]) |b> as a unitary."""
    sp = StatePreparation(np.sqrt(pmf))
    return UnitaryGate(Operator(sp).data, label=label)


def v_xi(model: LatentMixtureDemand) -> QuantumCircuit:
    """Build V_xi on [demand (N * log2(L) qubits), latent] registers."""
    bits = _n_bits(model.n_levels, "demand level")
    n_lat = n_latent_qubits(model)
    demand = QuantumRegister(model.n_stores * bits, "xi")
    regs = [demand]
    if n_lat:
        latent = QuantumRegister(n_lat, "k")
        regs.append(latent)
    qc = QuantumCircuit(*regs, name="V_xi")

    if n_lat:
        weights_padded = np.zeros(2**n_lat)
        weights_padded[: model.n_states] = model.weights
        qc.append(_loader_gate(weights_padded, "V_k"), latent[:])

    for i in range(model.n_stores):
        store_qubits = demand[i * bits : (i + 1) * bits]
        for k in range(model.n_states):
            loader = _loader_gate(model.cond_pmfs[k, i], f"V_xi[{i}|k={k}]")
            if n_lat:
                qc.append(loader.control(n_lat, ctrl_state=k), latent[:] + store_qubits)
            else:
                qc.append(loader, store_qubits)
    return qc


def demand_value_to_bins(v: int, n_stores: int, n_levels: int) -> tuple[int, ...]:
    """Decode the demand register integer into per-store bins (store 0 = LSB)."""
    bits = _n_bits(n_levels, "demand level")
    return tuple((v >> (bits * i)) & (n_levels - 1) for i in range(n_stores))


def bins_to_demand_value(bins: tuple[int, ...] | np.ndarray, n_levels: int) -> int:
    """Inverse of :func:`demand_value_to_bins`."""
    bits = _n_bits(n_levels, "demand level")
    return int(sum(int(b) << (bits * i) for i, b in enumerate(bins)))
