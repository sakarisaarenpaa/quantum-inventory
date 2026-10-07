"""Phase 4: F_sin correctness, local-layer parity, end-to-end outer loop."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from quantum_inventory.classical.exact import q_bounds, solve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.quantum.dqa import (
    DQALayout,
    anneal_statevector,
    cost_diagonal,
    dqa_layers_circuit_local,
    initial_state,
)
from quantum_inventory.quantum.hamiltonian import default_penalty_weight
from quantum_inventory.quantum.oracle import (
    f_sin_circuit,
    sin_oracle_calibration,
    total_cost_grid,
)
from quantum_inventory.quantum.pipeline import (
    balanced_push,
    build_dqa_sin_problem,
    build_problem,
    optimize_first_stage,
)
from quantum_inventory.quantum.state_prep import n_latent_qubits


def make_layout(inst, variant, y0):
    return DQALayout(
        variant=variant,
        n_stores=inst.model.n_stores,
        n_levels=inst.model.n_levels,
        n_recourse=inst.n_recourse,
        y0=y0,
        n_latent=n_latent_qubits(inst.model),
    )


# ----------------------------------------------------------------------- F_sin
@pytest.mark.parametrize("variant", ["penalty", "xy"])
def test_f_sin_on_basis_states(variant):
    """P(ancilla=1) on basis state (xi, z) must equal sin^2(pi/4 + c*q) exactly."""
    inst = load_instance("debug_small")
    y0, y = 1, (1, 0)
    tables = all_store_tables(y, inst.params, inst.model.tail, 2, inst.n_recourse)
    layout = make_layout(inst, variant, y0)
    grid = total_cost_grid(tables, 2, inst.n_recourse)
    oracle = sin_oracle_calibration(q_max=float(grid.max()), angle_budget=0.5)

    n_sys = layout.n_qubits + 1
    fsin = f_sin_circuit(
        [layout.store_diagonal(tables[i]) for i in range(2)],
        [layout.store_block(i) for i in range(2)],
        n_sys,
        n_sys - 1,
        oracle,
    )
    rng = np.random.default_rng(3)
    for v in rng.integers(0, 2**layout.n_qubits, size=12):
        qc = QuantumCircuit(n_sys)
        for b in range(layout.n_qubits):
            if (int(v) >> b) & 1:
                qc.x(b)
        qc.compose(fsin, inplace=True)
        p1 = Statevector(qc).probabilities([n_sys - 1])[1]
        v_xi_val = int(v) & (2**layout.dem_bits - 1)
        v_rec = (int(v) >> layout.dem_bits) & (2**layout.rec_bits - 1)
        q_tot = grid[v_xi_val, layout.decode_recourse(v_rec)]
        assert p1 == pytest.approx(float(oracle.a_of_q(q_tot)), abs=1e-10)


def test_sin_oracle_inversion_and_bias_correction():
    """On a known q-distribution the corrected inversion beats the raw one."""
    rng = np.random.default_rng(5)
    q = rng.uniform(0, 10, size=200)
    p = rng.dirichlet(np.ones(200))
    oracle = sin_oracle_calibration(q_max=10.0, angle_budget=0.5)
    a = float(p @ oracle.a_of_q(q))
    phi_true = float(p @ q)
    phi_raw, phi_corr = oracle.invert(a)
    assert abs(phi_corr - phi_true) < abs(phi_raw - phi_true)
    # the self-consistent correction (E[q^3] ~ phi_raw^3) recovers only part
    # of the bias for a broad q-distribution — Jensen: E[q^3] > (E q)^3
    assert abs(phi_corr - phi_true) / phi_true < 0.06


def test_sin_oracle_calibration_bounds():
    with pytest.raises(ValueError):
        sin_oracle_calibration(q_max=5.0, angle_budget=1.0)  # > pi/4


# ------------------------------------------------------------ local layers
@pytest.mark.parametrize("variant", ["penalty", "xy"])
def test_local_layers_match_fast_path(variant):
    """Per-store-diagonal circuit == global-diagonal fast path, gate-exactly."""
    inst = load_instance("debug_small", rho=0.5)
    y0, y = 1, (1, 0)
    tables = all_store_tables(y, inst.params, inst.model.tail, 2, inst.n_recourse)
    ql, qu = q_bounds(inst.model, tables, y0)
    lam = default_penalty_weight(ql, qu)
    layout = make_layout(inst, variant, y0)
    anneal_diag, _ = cost_diagonal(layout, tables, lam)
    fast = anneal_statevector(layout, inst.model, anneal_diag, n_layers=8)
    circ = dqa_layers_circuit_local(layout, tables, lam, n_layers=8)
    slow = initial_state(layout, inst.model).evolve(circ)
    assert np.abs(fast.data - slow.data).max() < 1e-10


# ---------------------------------------------------- end-to-end (debug scale)
def test_dqa_sin_statevector_recovers_phi():
    """A = F_sin(DQA(...)): inverted P(anc=1) must approach phi as T grows.

    The residual combines annealing delta and oracle bias; at T=96 on the
    debug ladder both are small.
    """
    inst = load_instance("debug_small", rho=0.6)
    prob = build_dqa_sin_problem(
        inst.model, inst.params, 1, (1, 0), inst.n_recourse, n_layers=96
    )
    a = float(Statevector(prob.a_circuit).probabilities([prob.objective_qubit])[1])
    _, phi_corr = prob.oracle.invert(a)
    # annealed expectation >= phi; inverted estimate must sit close above it
    assert phi_corr == pytest.approx(prob.phi_exact, abs=0.12)
    assert phi_corr > prob.phi_exact - 0.02


def test_balanced_push():
    assert balanced_push(4, 3, 3) == (2, 1, 1)
    assert balanced_push(0, 3, 3) == (0, 0, 0)
    assert balanced_push(10, 3, 3) is None


def test_outer_loop_statevector_finds_exact_argmin():
    """M4 gate at debug scale: the end-to-end argmin matches the exact x*."""
    inst = load_instance("debug_small", rho=0.6)
    candidates = [(2, (0, 0)), (1, (1, 0)), (1, (0, 1)), (0, (1, 1)), (0, (2, 0))]
    records = optimize_first_stage(
        inst.model, inst.params, inst.total_stock, inst.n_recourse,
        n_layers=96, candidates=candidates, estimator="statevector",
    )
    exact_best = min(records, key=lambda r: r.o_exact)
    est_best = min(records, key=lambda r: r.o_hat)
    assert est_best.y0 == exact_best.y0 and est_best.y == exact_best.y
    for r in records:
        # F_sin can undershoot phi (sin concavity: E[sin(2cq)] <= sin(2cE[q]))
        # on top of the annealing overshoot; both stay bounded at this scale
        assert abs(r.phi_hat - r.phi_exact) < 0.35


def test_outer_loop_iqae_runs_end_to_end():
    """Full chain with sampling: IQAE phi_hat lands near truth at debug scale."""
    inst = load_instance("debug_small", rho=0.6)
    records = optimize_first_stage(
        inst.model, inst.params, inst.total_stock, inst.n_recourse,
        n_layers=64, candidates=[(1, (1, 0))], estimator="iqae",
        iqae_epsilon=0.005, iqae_shots=200, seed=11,
    )
    r = records[0]
    assert r.oracle_queries > 0
    # phi precision ~ eps / c; allow annealing residual on top
    tol = 0.005 / build_dqa_sin_problem(
        inst.model, inst.params, 1, (1, 0), inst.n_recourse, 64
    ).oracle.c + 0.15
    assert abs(r.phi_hat - r.phi_exact) < tol


def test_phase2_exact_oracle_problem_still_builds():
    """Guard: Phase-4 additions must not disturb the Phase-2 chain."""
    inst = load_instance("debug_small", rho=0.5)
    prob = build_problem(inst.model, inst.params, 1, (1, 0), inst.n_recourse)
    a = float(Statevector(prob.a_circuit).probabilities([prob.objective_qubit])[1])
    assert a == pytest.approx(prob.a_exact, abs=1e-10)


def test_baseline_candidate_slice_is_sane():
    """The y0-slice used by the Fig.-5 experiment covers the exact optimum."""
    inst = load_instance("baseline")
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    slice_candidates = [
        (y0, balanced_push(inst.total_stock - y0, 3, 3))
        for y0 in range(inst.total_stock + 1)
        if balanced_push(inst.total_stock - y0, 3, 3) is not None
    ]
    assert (sol.best.y0, sol.best.y) in slice_candidates


def test_richardson_extrapolation_removes_annealing_bias():
    """Fixed-p Richardson on a delta-dominated (T, 2T) pair must beat raw."""
    from quantum_inventory.quantum.pipeline import (
        dqa_sin_statevector_phi,
        richardson_extrapolate,
    )

    inst = load_instance("debug_small", rho=0.6)
    # short times, where the annealing residual dominates the (small,
    # T-independent) oracle bias — the regime the extrapolation targets
    vals, phi = [], None
    for t in (8, 16):
        v, _, phi = dqa_sin_statevector_phi(
            inst.model, inst.params, 1, (1, 0), inst.n_recourse, t
        )
        vals.append(v)
    phi_inf = richardson_extrapolate(vals[0], vals[1])
    assert abs(phi_inf - phi) < abs(vals[-1] - phi)
    assert abs(phi_inf - phi) < 0.08


def test_richardson_helpers():
    from quantum_inventory.quantum.pipeline import (
        local_decay_exponent,
        richardson_extrapolate,
    )

    # exact power law with p matching the fixed exponent is recovered exactly
    phi_inf, c, p = 2.0, 3.0, 1.6
    v = [phi_inf + c * t**-p for t in (64, 128, 256)]
    assert richardson_extrapolate(v[0], v[1]) == pytest.approx(phi_inf, abs=1e-12)
    assert local_decay_exponent(*v) == pytest.approx(p, abs=1e-9)
    # degenerate ladder (already converged, e.g. y0=0) -> NaN exponent
    assert np.isnan(local_decay_exponent(2.0, 2.0, 2.0))


def test_outer_loop_rejects_candidates_off_the_stock_budget():
    inst = load_instance("debug_small")
    with pytest.raises(ValueError, match="does not allocate"):
        optimize_first_stage(
            inst.model, inst.params, inst.total_stock, inst.n_recourse,
            n_layers=4, candidates=[(1, (1, 1))],
        )
