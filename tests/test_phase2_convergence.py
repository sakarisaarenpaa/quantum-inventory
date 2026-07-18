"""Phase 2: the estimation chain must converge to Phase-0 ground truth.

Plan gate: 'Must converge to Phase 0 values within QAE discretization.
If not: bug, stop.'
"""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import grover_operator
from qiskit.quantum_info import Statevector

from quantum_inventory.classical.exact import scenario_recourse
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.quantum.estimators import canonical_qae_pmf, run_iqae
from quantum_inventory.quantum.oracle import f_exact_angles, total_cost_grid
from quantum_inventory.quantum.pipeline import build_problem, optimal_recourse_writer
from quantum_inventory.quantum.state_prep import demand_value_to_bins, v_xi


def small_problem(rho=0.6, y0=1, y=(1, 0)):
    inst = load_instance("debug_small", rho=rho)
    return inst, build_problem(inst.model, inst.params, y0=y0, y=y, n_recourse=inst.n_recourse)


def test_writer_produces_optimal_recourse_states():
    """After V_xi + W, all amplitude sits on (k, xi, z*(xi)) exactly."""
    inst = load_instance("debug_small", rho=0.5)
    model = inst.model
    y0, y = 1, (1, 0)
    tables = all_store_tables(y, inst.params, model.tail, model.n_levels, inst.n_recourse)

    dem_bits = model.n_stores * int(np.log2(model.n_levels))
    rec_bits = model.n_stores * int(np.log2(inst.n_recourse))
    qc = QuantumCircuit(dem_bits + rec_bits + 1)  # + latent qubit
    qc.compose(v_xi(model), qubits=list(range(dem_bits)) + [dem_bits + rec_bits], inplace=True)
    qc.compose(
        optimal_recourse_writer(model, tables, y0, inst.n_recourse),
        qubits=list(range(dem_bits + rec_bits)),
        inplace=True,
    )
    probs = Statevector(qc).probabilities(list(range(dem_bits + rec_bits)))

    bins = np.array(
        [
            demand_value_to_bins(v, model.n_stores, model.n_levels)
            for v in range(model.n_levels**model.n_stores)
        ]
    )
    q, z_star = scenario_recourse(tables, y0, bins)
    joint = model.joint_pmf()
    z_bits = int(np.log2(inst.n_recourse))
    for v_xi_val in range(model.n_levels**model.n_stores):
        v_z = sum(int(z) << (z_bits * i) for i, z in enumerate(z_star[v_xi_val]))
        for v_z_other in range(inst.n_recourse**model.n_stores):
            p = probs[v_xi_val + (v_z_other << dem_bits)]
            expected = joint[tuple(bins[v_xi_val])] if v_z_other == v_z else 0.0
            assert p == pytest.approx(expected, abs=1e-12)
        # every populated recourse state must respect the budget
        assert z_star[v_xi_val].sum() <= y0


def test_oracle_angle_grid_matches_tables():
    inst = load_instance("debug_small")
    model = inst.model
    tables = all_store_tables((1, 0), inst.params, model.tail, model.n_levels, inst.n_recourse)
    grid = total_cost_grid(tables, model.n_levels, inst.n_recourse)
    for v_xi_val in range(grid.shape[0]):
        bins = demand_value_to_bins(v_xi_val, model.n_stores, model.n_levels)
        for v_z in range(grid.shape[1]):
            zs = demand_value_to_bins(v_z, model.n_stores, inst.n_recourse)
            expected = sum(tables[i, bins[i], zs[i]] for i in range(model.n_stores))
            assert grid[v_xi_val, v_z] == pytest.approx(expected, abs=1e-12)
    ql, qu = grid.min(), grid.max()
    angles = f_exact_angles(tables, ql, qu, model.n_levels, inst.n_recourse)
    # angle index v_xi + L^N * v_z
    idx = 2 + grid.shape[0] * 1
    assert angles[idx] == pytest.approx(
        2 * np.arcsin(np.sqrt((grid[2, 1] - ql) / (qu - ql))), abs=1e-12
    )


@pytest.mark.parametrize("y0,y", [(0, (1, 1)), (1, (1, 0)), (2, (0, 0))])
def test_ancilla_amplitude_equals_phi_bar_exactly(y0, y):
    """P(ancilla = 1) after A must equal (phi - ql)/(qu - ql) to 1e-10.

    This is the Phase-2 acceptance gate, and — because the latent register is
    entangled and unmeasured throughout — also the pitfall-6 verification
    that leaving it in place preserves the amplitude being estimated.
    """
    _, prob = small_problem(rho=0.7, y0=y0, y=y)
    a_measured = Statevector(prob.a_circuit).probabilities([prob.objective_qubit])[1]
    assert a_measured == pytest.approx(prob.a_exact, abs=1e-10)
    assert prob.a_to_phi(a_measured) == pytest.approx(prob.phi_exact, abs=1e-8)


def test_writer_transpiles_phase_exactly():
    """Regression: bare MCX + idle qubits triggers qiskit's relative-phase
    dirty-ancilla synthesis, which silently corrupts Grover interference.
    The writer must be identical (up to global phase) before and after
    flattening to the u/cx basis.
    """
    from quantum_inventory.quantum.estimators import to_basis

    inst = load_instance("baseline")
    tables = all_store_tables(
        (1, 1, 1), inst.params, inst.model.tail, inst.model.n_levels, inst.n_recourse
    )
    writer = optimal_recourse_writer(inst.model, tables, 3, inst.n_recourse)
    rng = np.random.default_rng(17)
    v = rng.normal(size=2**writer.num_qubits) + 1j * rng.normal(size=2**writer.num_qubits)
    v /= np.linalg.norm(v)
    a = Statevector(v).evolve(writer).data
    b = Statevector(v).evolve(to_basis(writer)).data
    phase = a[np.argmax(np.abs(a))] / b[np.argmax(np.abs(b))]
    assert np.abs(a - phase * b).max() < 1e-10


def test_grover_rotation_law_at_baseline_scale():
    """P(good) after Q^k A|0> must follow sin^2((2k+1) theta) exactly.

    This is the property the relative-phase MCX bug broke at 15 qubits while
    every forward-probability check still passed.
    """
    from quantum_inventory.quantum.estimators import to_basis

    inst = load_instance("baseline")
    prob = build_problem(inst.model, inst.params, y0=3, y=(1, 1, 1), n_recourse=inst.n_recourse)
    theta = np.arcsin(np.sqrt(prob.a_exact))
    flat_q = to_basis(prob.grover)
    state = Statevector(to_basis(prob.a_circuit))
    for k in range(3):
        p_good = state.probabilities([prob.objective_qubit])[1]
        assert p_good == pytest.approx(np.sin((2 * k + 1) * theta) ** 2, abs=1e-9)
        state = state.evolve(flat_q)


def test_canonical_qae_convention_on_known_amplitude():
    """Pin the b -> sin^2(pi*b/2^m) convention on a 1-qubit toy with known a."""
    a_true = 0.3
    qc = QuantumCircuit(1)
    qc.ry(2 * np.arcsin(np.sqrt(a_true)), 0)
    flip = QuantumCircuit(1)
    flip.z(0)
    dist = canonical_qae_pmf(qc, grover_operator(oracle=flip, state_preparation=qc), m=6)
    modal_a = dist.a_grid[int(np.argmax(dist.probs))]
    grid_spacing = np.pi / 2**6  # d(sin^2)/db <= pi/2^m
    assert abs(modal_a - a_true) <= grid_spacing
    assert dist.mean_estimate() == pytest.approx(a_true, abs=0.02)


def test_canonical_qae_on_inventory_problem():
    """QAE on the full A (latent entangled) must localize on a_exact."""
    _, prob = small_problem(rho=0.6, y0=1, y=(1, 0))
    dist = canonical_qae_pmf(prob.a_circuit, prob.grover, m=5)
    modal_a = dist.a_grid[int(np.argmax(dist.probs))]
    assert abs(modal_a - prob.a_exact) <= np.pi / 2**5
    assert dist.mean_estimate() == pytest.approx(prob.a_exact, abs=0.05)


def test_iqae_estimates_phi_within_ci():
    inst, prob = small_problem(rho=0.6, y0=1, y=(1, 0))
    out = run_iqae(prob, epsilon_target=0.01, alpha=0.05, shots=200, seed=42)
    lo, hi = out.confidence_interval
    assert lo - 1e-9 <= prob.phi_exact <= hi + 1e-9
    assert abs(out.a_hat - prob.a_exact) < 0.02
    assert out.oracle_queries > 0
