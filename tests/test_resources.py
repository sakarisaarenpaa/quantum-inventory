"""Resource model: formulas agree with the actual circuit layouts."""

import pytest

from quantum_inventory.config import load_instance
from quantum_inventory.quantum.dqa import DQALayout
from quantum_inventory.quantum.resources import (
    ResourceParams,
    estimate,
    grover_applications,
    qubit_count,
    recourse_register_size,
)
from quantum_inventory.quantum.state_prep import n_latent_qubits


def test_qubit_count_matches_layout():
    for name, y0 in (("baseline", 3), ("debug_small", 1)):
        inst = load_instance(name)
        layout = DQALayout(
            variant="xy",
            n_stores=inst.model.n_stores,
            n_levels=inst.model.n_levels,
            n_recourse=inst.n_recourse,
            y0=y0,
            n_latent=n_latent_qubits(inst.model),
        )
        assert qubit_count(
            inst.model.n_stores, inst.model.n_levels, inst.n_recourse,
            inst.model.n_states, y0,
        ) == layout.n_qubits + 1  # + F_sin ancilla
        assert recourse_register_size(
            inst.model.n_stores, inst.n_recourse, y0
        ) == layout.rec_bits


def test_grover_count_independent_of_n():
    m3 = estimate(3).grover_apps
    m1000 = estimate(1000).grover_apps
    assert m3 == pytest.approx(m1000)
    assert grover_applications(0.005, ResourceParams()) > grover_applications(
        0.02, ResourceParams()
    )


def test_totals_scale_sensibly():
    e10, e100 = estimate(10), estimate(100)
    assert e100.qubits > e10.qubits
    assert e100.cx_total_poly > e10.cx_total_poly
    assert e100.cx_total_worst > e100.cx_total_poly  # exponential regime dominates
    # ring mixer strictly cheaper per layer than the full SWAP network
    assert estimate(100, mixer="ring").cx_per_layer < e100.cx_per_layer
