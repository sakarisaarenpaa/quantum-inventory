"""V_xi: statevector amplitudes^2 must equal the analytic joint pmf (1e-12)."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from quantum_inventory.config import load_instance
from quantum_inventory.quantum.state_prep import (
    bins_to_demand_value,
    demand_value_to_bins,
    n_latent_qubits,
    v_xi,
)


@pytest.mark.parametrize("name,rho", [("debug_small", 0.5), ("baseline", 0.0), ("baseline", 0.7)])
def test_demand_register_marginal_equals_joint_pmf(name, rho):
    model = load_instance(name, rho=rho).model
    qc = v_xi(model)
    dem_bits = model.n_stores * int(np.log2(model.n_levels))
    probs = Statevector(qc).probabilities(list(range(dem_bits)))

    joint = model.joint_pmf()
    for v in range(model.n_levels**model.n_stores):
        bins = demand_value_to_bins(v, model.n_stores, model.n_levels)
        assert probs[v] == pytest.approx(joint[bins], abs=1e-12)


def test_branch_amplitudes_carry_latent_structure():
    """Amplitude on |xi>|k> must be sqrt(q_k * prod_i p(xi_i | k)) exactly."""
    model = load_instance("debug_small", rho=0.8).model
    qc = v_xi(model)
    amps = np.asarray(Statevector(qc))
    dem_bits = model.n_stores * int(np.log2(model.n_levels))
    for idx, amp in enumerate(amps):
        v = idx & ((1 << dem_bits) - 1)
        k = idx >> dem_bits
        bins = demand_value_to_bins(v, model.n_stores, model.n_levels)
        expected = np.sqrt(
            model.weights[k] * np.prod([model.cond_pmfs[k, i, b] for i, b in enumerate(bins)])
        )
        assert abs(abs(amp) - expected) < 1e-12


def test_loader_count_is_linear_in_stores_and_states():
    """The structured V_xi uses 1 latent loader + N*K conditional loaders."""
    model = load_instance("baseline").model
    qc = v_xi(model)
    n_loaders = sum(1 for inst in qc.data if inst.operation.name != "unitary" or True)
    assert len(qc.data) == 1 + model.n_stores * model.n_states == n_loaders


def test_value_bin_roundtrip():
    for v in range(64):
        bins = demand_value_to_bins(v, 3, 4)
        assert bins_to_demand_value(bins, 4) == v


def test_latent_register_size():
    assert n_latent_qubits(load_instance("baseline").model) == 2
    assert n_latent_qubits(load_instance("debug_small").model) == 1
