"""Assemble A = F (U ⊗ I) and the Grover operator Q (plan Sec. 4.6, Phase 2).

Phase-2 mode ("perfectly converged optimizer", paper Fig. 4): instead of DQA,
the recourse register is written by a classically-derived lookup circuit W
mapping |xi_omega>|0> -> |xi_omega>|z*_omega>, which prepares |psi*_x>
exactly.  This isolates the QAE estimation chain from the annealer; the DQA
(Phase 3) later replaces W.

Register order (little-endian): demand (N*log2(L)), recourse (N*log2(Z)),
latent (log2 K), ancilla (1).  The first stage x = (y0, y) never enters the
circuit — it is baked into the cost tables classically (paper Sec. 2.2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import MCPhaseGate, StatePreparation, grover_operator

from ..classical.exact import expected_value_function, q_bounds, scenario_recourse
from ..cost_tables import CostParams, all_store_tables, first_stage_cost
from ..demand_model import LatentMixtureDemand
from .oracle import SinOracle, f_exact_gate
from .state_prep import (
    demand_value_to_bins,
    n_latent_qubits,
    v_xi,
)


def optimal_recourse_writer(
    model: LatentMixtureDemand, tables: np.ndarray, y0: int, n_recourse: int
) -> QuantumCircuit:
    """W: |xi>|0>_z -> |xi>|z*(xi)>, from the exact per-scenario recourse solve.

    One multi-controlled X per set bit of each scenario's encoded z*; the
    recourse register starts at |0>, so the map is exact on the reachable
    subspace.

    The multi-controlled X is built as X-wrap + H * MCPhase(pi) * H rather
    than ``XGate().control(...)``: when idle qubits are present, qiskit's
    transpiler synthesizes a bare MCX with a relative-phase dirty-ancilla
    method, which is only correct up to phases on the control states —
    invisible in forward probabilities but fatal inside the Grover operator's
    interference.  MCPhase synthesis is phase-exact.
    """
    n_stores, n_levels = model.n_stores, model.n_levels
    dem_bits = model.n_stores * int(np.log2(n_levels))
    rec_bits = model.n_stores * int(np.log2(n_recourse))
    demand = QuantumRegister(dem_bits, "xi")
    recourse = QuantumRegister(rec_bits, "z")
    qc = QuantumCircuit(demand, recourse, name="W_z*")

    # scenarios in circuit order (store 0 = LSB of the demand register value)
    bins = np.array(
        [demand_value_to_bins(v, n_stores, n_levels) for v in range(n_levels**n_stores)]
    )
    _, z_star = scenario_recourse(tables, y0, bins)
    z_bits = int(np.log2(n_recourse))
    for scenario, zs in enumerate(z_star):
        v_z = sum(int(z) << (z_bits * i) for i, z in enumerate(zs))
        if v_z == 0:
            continue
        for b in range(dem_bits):          # open controls -> X wrap
            if not (scenario >> b) & 1:
                qc.x(demand[b])
        for bit in range(rec_bits):
            if (v_z >> bit) & 1:
                qc.h(recourse[bit])
                qc.append(MCPhaseGate(np.pi, dem_bits), demand[:] + [recourse[bit]])
                qc.h(recourse[bit])
        for b in range(dem_bits):
            if not (scenario >> b) & 1:
                qc.x(demand[b])
    return qc


@dataclass(frozen=True)
class PreparedProblem:
    """The QAE estimation problem for one first-stage candidate x."""

    a_circuit: QuantumCircuit      # A = F (W V_xi ⊗ I), ancilla is the last qubit
    grover: QuantumCircuit         # Q = A S_0 A^dag S_chi
    ql: float
    qu: float
    a_exact: float                 # exact ancilla-|1> probability (phi_bar)
    phi_exact: float               # exact expected value function
    n_system_qubits: int

    @property
    def objective_qubit(self) -> int:
        return self.n_system_qubits - 1

    def a_to_phi(self, a: float) -> float:
        """Map an amplitude estimate to phi_hat (paper: a*(qu-ql) + ql)."""
        return a * (self.qu - self.ql) + self.ql


def build_problem(
    model: LatentMixtureDemand,
    params: CostParams,
    y0: int,
    y: tuple[int, ...],
    n_recourse: int,
) -> PreparedProblem:
    """Build A and Q for candidate x = (y0, y) in perfectly-converged mode."""
    n_levels = model.n_levels
    tables = all_store_tables(y, params, model.tail, n_levels, n_recourse)
    ql, qu = q_bounds(model, tables, y0)
    phi = expected_value_function(model, tables, y0)

    dem_bits = model.n_stores * int(np.log2(n_levels))
    rec_bits = model.n_stores * int(np.log2(n_recourse))
    n_lat = n_latent_qubits(model)

    demand = QuantumRegister(dem_bits, "xi")
    recourse = QuantumRegister(rec_bits, "z")
    regs = [demand, recourse]
    if n_lat:
        latent = QuantumRegister(n_lat, "k")
        regs.append(latent)
    ancilla = QuantumRegister(1, "anc")
    regs.append(ancilla)
    qc = QuantumCircuit(*regs, name="A")

    prep = v_xi(model)
    qc.compose(prep, qubits=demand[:] + (latent[:] if n_lat else []), inplace=True)
    writer = optimal_recourse_writer(model, tables, y0, n_recourse)
    qc.compose(writer, qubits=demand[:] + recourse[:], inplace=True)
    qc.append(
        f_exact_gate(tables, ql, qu, n_levels, n_recourse),
        [ancilla[0]] + demand[:] + recourse[:],
    )

    n_sys = qc.num_qubits
    # phase-flip the good state (ancilla |1>); GroverOperator adds S_0 and A, A^dag
    flip = QuantumCircuit(n_sys, name="S_chi")
    flip.z(n_sys - 1)
    grover = grover_operator(oracle=flip, state_preparation=qc)

    return PreparedProblem(
        a_circuit=qc,
        grover=grover,
        ql=ql,
        qu=qu,
        a_exact=(phi - ql) / (qu - ql),
        phi_exact=phi,
        n_system_qubits=n_sys,
    )


def build_tail_problem(
    model: LatentMixtureDemand,
    params: CostParams,
    y0: int,
    y: tuple[int, ...],
    n_recourse: int,
    thresh: float,
) -> PreparedProblem:
    """Build A and Q for the tail-risk estimand P(Q(x, xi) >= thresh).

    Identical to :func:`build_problem` except the cost oracle is replaced by
    the threshold indicator F_thresh, so the ancilla-|1> amplitude is the
    tail probability itself: a_exact = phi_exact = P(Q >= thresh) and
    ``a_to_phi`` is the identity (ql = 0, qu = 1).  This is the estimand on
    which classical variance reduction collapses (Phase 6) while the QAE
    chain is unchanged — the amplitude is native.
    """
    from ..classical.exact import tail_probability
    from .oracle import f_threshold_gate

    n_levels = model.n_levels
    tables = all_store_tables(y, params, model.tail, n_levels, n_recourse)
    p_exact = tail_probability(model, tables, y0, thresh)

    dem_bits = model.n_stores * int(np.log2(n_levels))
    rec_bits = model.n_stores * int(np.log2(n_recourse))
    n_lat = n_latent_qubits(model)

    demand = QuantumRegister(dem_bits, "xi")
    recourse = QuantumRegister(rec_bits, "z")
    regs = [demand, recourse]
    if n_lat:
        latent = QuantumRegister(n_lat, "k")
        regs.append(latent)
    ancilla = QuantumRegister(1, "anc")
    regs.append(ancilla)
    qc = QuantumCircuit(*regs, name="A_tail")

    prep = v_xi(model)
    qc.compose(prep, qubits=demand[:] + (latent[:] if n_lat else []), inplace=True)
    writer = optimal_recourse_writer(model, tables, y0, n_recourse)
    qc.compose(writer, qubits=demand[:] + recourse[:], inplace=True)
    qc.append(
        f_threshold_gate(tables, thresh, n_levels, n_recourse),
        [ancilla[0]] + demand[:] + recourse[:],
    )

    n_sys = qc.num_qubits
    flip = QuantumCircuit(n_sys, name="S_chi")
    flip.z(n_sys - 1)
    grover = grover_operator(oracle=flip, state_preparation=qc)

    return PreparedProblem(
        a_circuit=qc,
        grover=grover,
        ql=0.0,
        qu=1.0,
        a_exact=p_exact,
        phi_exact=p_exact,
        n_system_qubits=n_sys,
    )


# --------------------------------------------------------- Phase 4: full chain
@dataclass(frozen=True)
class SinProblem:
    """QAE problem for DQA + F_sin (Phase 4): A = F_sin (DQA (V_S ⊗ V_xi))."""

    a_circuit: QuantumCircuit
    grover: QuantumCircuit
    oracle: SinOracle
    phi_exact: float           # exact expected value function (ground truth)
    first_stage: float         # f(x), classical
    y0: int
    y: tuple[int, ...]
    n_system_qubits: int

    @property
    def objective_qubit(self) -> int:
        return self.n_system_qubits - 1

    def a_to_phi(self, a: float) -> float:
        """Bias-corrected phi_hat from an amplitude estimate (see SinOracle)."""
        return self.oracle.invert(a)[1]


def build_dqa_sin_problem(
    model: LatentMixtureDemand,
    params: CostParams,
    y0: int,
    y: tuple[int, ...],
    n_recourse: int,
    n_layers: int,
    variant: str = "xy",
    angle_budget: float = 0.5,
    lam: float | None = None,
) -> SinProblem:
    """Assemble the end-to-end A for candidate x: state prep, anneal, F_sin."""
    from .dqa import (
        DQALayout,
        dicke_amplitudes,
        dqa_layers_circuit_local,
    )
    from .hamiltonian import default_penalty_weight
    from .oracle import f_sin_circuit, sin_oracle_calibration, total_cost_grid

    tables = all_store_tables(y, params, model.tail, model.n_levels, n_recourse)
    layout = DQALayout(
        variant=variant,
        n_stores=model.n_stores,
        n_levels=model.n_levels,
        n_recourse=n_recourse,
        y0=y0,
        n_latent=n_latent_qubits(model),
    )
    if lam is None and variant == "penalty":
        ql, qu = q_bounds(model, tables, y0)
        lam = default_penalty_weight(ql, qu)
    grid = total_cost_grid(tables, model.n_levels, n_recourse)
    oracle = sin_oracle_calibration(q_max=float(grid.max()), angle_budget=angle_budget)

    n_sys = layout.n_qubits + 1                     # + ancilla (last qubit)
    qc = QuantumCircuit(n_sys, name="A_dqa_sin")
    dem = list(range(layout.dem_bits))
    rec = layout.recourse_qubits()
    lat = list(range(layout.dem_bits + layout.rec_bits, layout.n_qubits))
    qc.compose(v_xi(model), qubits=dem + lat, inplace=True)
    if variant == "penalty":
        for q in rec:
            qc.h(q)
    else:
        qc.append(StatePreparation(dicke_amplitudes(layout.rec_bits, y0)), rec)
    qc.compose(
        dqa_layers_circuit_local(layout, tables, lam, n_layers),
        qubits=list(range(layout.n_qubits)),
        inplace=True,
    )
    qc.compose(
        f_sin_circuit(
            store_diagonals=[layout.store_diagonal(tables[i]) for i in range(model.n_stores)],
            store_qubit_blocks=[layout.store_block(i) for i in range(model.n_stores)],
            n_qubits=n_sys,
            ancilla=n_sys - 1,
            oracle=oracle,
        ),
        inplace=True,
    )

    flip = QuantumCircuit(n_sys, name="S_chi")
    flip.z(n_sys - 1)
    return SinProblem(
        a_circuit=qc,
        grover=grover_operator(oracle=flip, state_preparation=qc),
        oracle=oracle,
        phi_exact=expected_value_function(model, tables, y0),
        first_stage=first_stage_cost(y0, y, params),
        y0=y0,
        y=tuple(int(v) for v in y),
        n_system_qubits=n_sys,
    )


def balanced_push(units: int, n_stores: int, y_max: int) -> tuple[int, ...] | None:
    """Spread ``units`` across stores as evenly as possible (None if impossible)."""
    if units > n_stores * y_max:
        return None
    base, extra = divmod(units, n_stores)
    if base >= y_max and extra > 0:
        return None
    return tuple(base + (1 if i < extra else 0) for i in range(n_stores))


@dataclass(frozen=True)
class OuterLoopRecord:
    """One candidate's evaluation in the end-to-end optimization."""

    y0: int
    y: tuple[int, ...]
    o_exact: float
    phi_exact: float
    phi_hat_raw: float
    phi_hat: float
    o_hat: float
    a_hat: float
    oracle_queries: int        # 0 for the statevector estimator


def optimize_first_stage(
    model: LatentMixtureDemand,
    params: CostParams,
    total_stock: int,
    n_recourse: int,
    n_layers: int,
    candidates: list[tuple[int, tuple[int, ...]]],
    estimator: str = "statevector",
    variant: str = "xy",
    angle_budget: float = 0.5,
    iqae_epsilon: float = 0.01,
    iqae_shots: int = 100,
    seed: int | None = None,
) -> list[OuterLoopRecord]:
    """Phase-4 outer loop: quantum phi_hat per candidate, classical argmin.

    estimator='statevector' reads P(ancilla=1) exactly (isolates annealing +
    oracle bias from sampling noise); 'iqae' runs the full estimation chain.
    """
    from qiskit.quantum_info import Statevector

    records = []
    for y0, y in candidates:
        prob = build_dqa_sin_problem(
            model, params, y0, y, n_recourse, n_layers,
            variant=variant, angle_budget=angle_budget,
        )
        if estimator == "statevector":
            a_hat = float(
                Statevector(prob.a_circuit).probabilities([prob.objective_qubit])[1]
            )
            queries = 0
        elif estimator == "iqae":
            from .estimators import run_iqae

            out = run_iqae(prob, epsilon_target=iqae_epsilon, shots=iqae_shots, seed=seed)
            a_hat, queries = out.a_hat, out.oracle_queries
        else:
            raise ValueError(f"unknown estimator {estimator!r}")
        phi_raw, phi_corr = prob.oracle.invert(a_hat)
        records.append(
            OuterLoopRecord(
                y0=y0,
                y=tuple(int(v) for v in y),
                o_exact=prob.first_stage + prob.phi_exact,
                phi_exact=prob.phi_exact,
                phi_hat_raw=phi_raw,
                phi_hat=phi_corr,
                o_hat=prob.first_stage + phi_corr,
                a_hat=a_hat,
                oracle_queries=queries,
            )
        )
    return records


# ------------------------------------------- Phase 4b: delta -> 0 extrapolation
def dqa_sin_statevector_phi(
    model: LatentMixtureDemand,
    params: CostParams,
    y0: int,
    y: tuple[int, ...],
    n_recourse: int,
    n_layers: int,
    angle_budget: float = 0.5,
) -> tuple[float, float, float]:
    """(phi_hat, delta, phi_exact) for one candidate at one annealing time.

    Fast-path anneal (gate-identical to the circuit; see parity tests) plus
    the classical F_sin map: P(1) = sum_v p(v) sin^2(pi/4 + c q_v), then the
    bias-corrected inversion.  No sampling — isolates the systematic errors.
    """
    from .dqa import DQALayout, anneal_statevector, cost_diagonal
    from .oracle import sin_oracle_calibration, total_cost_grid

    tables = all_store_tables(y, params, model.tail, model.n_levels, n_recourse)
    layout = DQALayout(
        variant="xy", n_stores=model.n_stores, n_levels=model.n_levels,
        n_recourse=n_recourse, y0=y0, n_latent=n_latent_qubits(model),
    )
    anneal_diag, report_diag = cost_diagonal(layout, tables, None)
    sv = anneal_statevector(layout, model, anneal_diag, n_layers)
    n_dr = 2 ** (layout.dem_bits + layout.rec_bits)
    p_dr = (np.abs(np.asarray(sv.data).reshape(-1, n_dr)) ** 2).sum(axis=0)
    grid = total_cost_grid(tables, model.n_levels, n_recourse)
    oracle = sin_oracle_calibration(float(grid.max()), angle_budget)
    a = float(p_dr @ oracle.a_of_q(report_diag))
    phi = expected_value_function(model, tables, y0)
    return oracle.invert(a)[1], float(p_dr @ report_diag - phi), phi


DELTA_DECAY_EXPONENT = 1.6
"""Asymptotic annealing-residual decay delta ~ T^-p, measured in Phase 3
(baseline xy variant, T = 128 -> 256 segment).  Used as a FIXED exponent for
Richardson extrapolation: the local exponent drifts upward with T (transient
-> adiabatic), so self-estimated ratios (Aitken) badly overshoot — on the
Phase-3 baseline sequence Aitken lands at -0.39 where fixed p = 1.6 leaves
+0.066 of a raw +0.245 residual."""


def richardson_extrapolate(
    v_t: float, v_2t: float, p: float = DELTA_DECAY_EXPONENT
) -> float:
    """T -> infinity limit from estimates at annealing times T and 2T.

    Assumes phi_hat(T) = phi_inf + C * T^(-p) with the decay exponent p
    KNOWN (measured independently; see DELTA_DECAY_EXPONENT):
        phi_inf = (v(2T) * 2^p - v(T)) / (2^p - 1).
    Removes the x-dependent annealing residual delta(x); the T-independent
    F_sin oracle bias remains.  Only worth applying while delta dominates
    that bias floor — extrapolating an already-converged sequence just
    amplifies the floor.
    """
    return (v_2t * 2.0**p - v_t) / (2.0**p - 1.0)


def local_decay_exponent(v_t: float, v_2t: float, v_4t: float) -> float:
    """Observed local exponent log2(d1/d2) from a (T, 2T, 4T) ladder.

    Reported for transparency next to the fixed-p correction; NaN when the
    differences are degenerate (already converged, e.g. y0 = 0)."""
    d1, d2 = v_t - v_2t, v_2t - v_4t
    if abs(d1) < 1e-12 or abs(d2) < 1e-12 or d1 * d2 <= 0:
        return float("nan")
    return float(np.log2(d1 / d2))
