"""Resource model: formulas agree with the actual circuit layouts."""

import pytest

from quantum_inventory.config import load_instance
from quantum_inventory.quantum.dqa import DQALayout
from quantum_inventory.quantum.resources import (
    ResourceParams,
    estimate,
    grover_applications,
    noise_limited_amplitude_error,
    noise_limited_grover_power,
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


def test_noise_limited_power_and_error():
    """Phase-7 noise cap: monotone in p2, MC rate recovered at k_max = 0."""
    powers = [noise_limited_grover_power(p2) for p2 in (1e-7, 1e-6, 1e-5, 1e-4)]
    assert powers == sorted(powers, reverse=True)
    assert powers[-1] == 0                     # current-hardware regime: pure MC
    assert noise_limited_grover_power(1e-7) > 100
    a, m = 0.013, 32_768
    assert noise_limited_amplitude_error(m, 0, a) == pytest.approx(
        (a * (1 - a) / m) ** 0.5
    )
    assert noise_limited_amplitude_error(m, 50, a) < noise_limited_amplitude_error(
        m, 5, a
    )
