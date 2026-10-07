"""Phase 3: H_Q eigenvalues, both encodings, mixer symmetry, DQA convergence."""

import numpy as np
import pytest

from quantum_inventory.classical.exact import q_bounds
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.quantum.dqa import (
    DQALayout,
    anneal_statevector,
    cost_diagonal,
    dicke_amplitudes,
    dqa_layers_circuit,
    initial_state,
    run_dqa,
)
from quantum_inventory.quantum.hamiltonian import (
    binary_store_diagonal,
    default_penalty_weight,
    penalty_diagonal,
    unary_store_diagonal,
    walsh_hadamard_coeffs,
    z_locality,
)
from quantum_inventory.quantum.oracle import total_cost_grid
from quantum_inventory.quantum.state_prep import demand_value_to_bins


def make_layout(inst, variant, y0):
    from quantum_inventory.quantum.state_prep import n_latent_qubits

    return DQALayout(
        variant=variant,
        n_stores=inst.model.n_stores,
        n_levels=inst.model.n_levels,
        n_recourse=inst.n_recourse,
        y0=y0,
        n_latent=n_latent_qubits(inst.model),
    )


# ------------------------------------------------------------------ H_Q pieces
def test_binary_store_diagonal_indexing():
    table = np.arange(16, dtype=float).reshape(4, 4)  # [bin, z]
    diag = binary_store_diagonal(table)
    for b in range(4):
        for z in range(4):
            assert diag[b + 4 * z] == table[b, z]


def test_unary_store_diagonal_popcount():
    table = np.arange(16, dtype=float).reshape(4, 4)
    diag = unary_store_diagonal(table, unary_bits=3)
    for v_u in range(8):
        z = bin(v_u).count("1")
        for b in range(4):
            assert diag[b + 4 * v_u] == table[b, z]


def test_walsh_hadamard_roundtrip_and_locality():
    """H = sum_s c_s prod_{j in s} Z_j must reproduce the diagonal exactly."""
    rng = np.random.default_rng(4)
    diag = rng.normal(size=16)
    coeffs = walsh_hadamard_coeffs(diag)
    rebuilt = np.empty_like(diag)
    for v in range(16):
        rebuilt[v] = sum(
            c * (-1) ** bin(s & v).count("1") for s, c in enumerate(coeffs)
        )
    np.testing.assert_allclose(rebuilt, diag, atol=1e-12)
    assert z_locality(coeffs) <= 4  # per-store block is (log2 L + log2 Z)-local


def test_penalty_diagonal_values():
    pen = penalty_diagonal(n_stores=2, n_recourse=4, y0=1, lam=10.0)
    for v_z in range(16):
        zs = demand_value_to_bins(v_z, 2, 4)
        assert pen[v_z] == pytest.approx(10.0 * max(sum(zs) - 1, 0), abs=1e-12)


def test_cost_diagonal_reporting_matches_grid():
    inst = load_instance("baseline")
    tables = all_store_tables((1, 1, 1), inst.params, inst.model.tail, 4, inst.n_recourse)
    grid = total_cost_grid(tables, 4, inst.n_recourse)
    for variant in ("penalty", "xy"):
        layout = make_layout(inst, variant, y0=2)
        anneal, report = cost_diagonal(layout, tables, lam=100.0)
        n_dem = 2**layout.dem_bits
        rng = np.random.default_rng(8)
        for v in rng.integers(0, report.shape[0], size=50):
            v_xi, v_rec = int(v) % n_dem, int(v) // n_dem
            assert report[v] == pytest.approx(
                grid[v_xi, layout.decode_recourse(v_rec)], abs=1e-12
            )
        if variant == "penalty":
            infeasible = anneal - report
            assert infeasible.min() == 0.0 and infeasible.max() > 0.0


# --------------------------------------------------------------- initial state
def test_initial_state_penalty_variant():
    inst = load_instance("debug_small", rho=0.6)
    layout = make_layout(inst, "penalty", y0=1)
    probs = np.abs(initial_state(layout, inst.model).data) ** 2
    n_dem, n_rec = 2**layout.dem_bits, 2**layout.rec_bits
    # demand marginal must equal the joint pmf; recourse must be uniform
    p = probs.reshape(-1, n_rec, n_dem)  # [latent, rec, dem]
    dem_marg = p.sum(axis=(0, 1))
    for v in range(n_dem):
        bins = demand_value_to_bins(v, inst.model.n_stores, inst.model.n_levels)
        assert dem_marg[v] == pytest.approx(inst.model.joint_pmf()[bins], abs=1e-12)
    rec_marg = p.sum(axis=(0, 2))
    np.testing.assert_allclose(rec_marg, np.full(n_rec, 1 / n_rec), atol=1e-12)


def test_initial_state_xy_variant_is_feasible_dicke():
    inst = load_instance("debug_small", rho=0.6)
    y0 = 1
    layout = make_layout(inst, "xy", y0)
    probs = np.abs(initial_state(layout, inst.model).data) ** 2
    n_dem, n_rec = 2**layout.dem_bits, 2**layout.rec_bits
    p = probs.reshape(-1, n_rec, n_dem)
    rec_marg = p.sum(axis=(0, 2))
    weights = np.array([bin(v).count("1") for v in range(n_rec)])
    assert rec_marg[weights != y0].max() < 1e-15
    on_shell = rec_marg[weights == y0]
    np.testing.assert_allclose(on_shell, np.full(on_shell.shape, 1 / on_shell.shape[0]),
                               atol=1e-12)


def test_dicke_amplitudes_normalized():
    amps = dicke_amplitudes(5, 2)
    assert np.isclose((amps**2).sum(), 1.0)
    assert np.count_nonzero(amps) == 10  # C(5,2)


# ------------------------------------------------------- anneal + convergence
@pytest.mark.parametrize("variant", ["penalty", "xy"])
def test_fast_path_matches_circuit(variant):
    """anneal_statevector == initial_state evolved by dqa_layers_circuit."""
    inst = load_instance("debug_small", rho=0.5)
    y0, y = 1, (1, 0)
    tables = all_store_tables(y, inst.params, inst.model.tail, 2, inst.n_recourse)
    ql, qu = q_bounds(inst.model, tables, y0)
    layout = make_layout(inst, variant, y0)
    anneal_diag, _ = cost_diagonal(layout, tables, default_penalty_weight(ql, qu))
    fast = anneal_statevector(layout, inst.model, anneal_diag, n_layers=6)
    circ = dqa_layers_circuit(layout, anneal_diag, n_layers=6)
    slow = initial_state(layout, inst.model).evolve(circ)
    assert np.abs(fast.data - slow.data).max() < 1e-10


@pytest.mark.parametrize("variant", ["penalty", "xy"])
def test_dqa_converges_with_annealing_time(variant):
    """delta >= 0 (variational bound) and decreases with longer anneal."""
    inst = load_instance("debug_small", rho=0.6)
    res_short = run_dqa(inst.model, inst.params, 1, (1, 0), inst.n_recourse,
                        n_layers=4, variant=variant)
    res_long = run_dqa(inst.model, inst.params, 1, (1, 0), inst.n_recourse,
                       n_layers=96, variant=variant)
    assert res_short.delta >= -1e-9 and res_long.delta >= -1e-9
    assert res_long.delta < res_short.delta
    assert res_long.delta < 0.1  # near-converged on the debug ladder
    assert np.all(res_long.scenario_overlap >= -1e-12)
    assert np.all(res_long.scenario_overlap <= 1 + 1e-12)
    assert res_long.scenario_overlap.mean() > res_short.scenario_overlap.mean()


def test_xy_variant_conserves_feasibility_exactly():
    inst = load_instance("debug_small", rho=0.6)
    res = run_dqa(inst.model, inst.params, 1, (1, 0), inst.n_recourse,
                  n_layers=24, variant="xy")
    assert res.feasible_prob == pytest.approx(1.0, abs=1e-10)


def test_penalty_variant_suppresses_infeasible_mass():
    inst = load_instance("debug_small", rho=0.6)
    res = run_dqa(inst.model, inst.params, 1, (1, 0), inst.n_recourse,
                  n_layers=96, variant="penalty")
    assert res.feasible_prob > 0.9


def test_layout_rejects_unknown_variant():
    with pytest.raises(ValueError, match="unknown variant"):
        DQALayout(variant="XY", n_stores=2, n_levels=2, n_recourse=2, y0=1, n_latent=1)
