"""DQA — digitized quantum annealing for the recourse problem (plan Sec. 4.4).

NOT variational: linear schedule a(t) = t/T, b(t) = 1 - t/T with dt = 1
(paper Eq. 43 convention: layer l applies U_Q(l/T) then U_M(1 - l/T)).  The
distribution register (latent + demand) is control logic only; the mixer acts
exclusively on the recourse (+ slack) register (paper Eq. 18).  The first
stage x never enters the circuit.

Two constraint treatments (plan Sec. 4.2):

(a) ``penalty``: binary-encoded z, V_S = H^(x)rec, transverse-field mixer,
    penalty lambda*(sum z_i - y0)^+ folded into the cost diagonal.  Simple;
    wastes amplitude on infeasible states.
(b) ``xy``: popcount-unary z (Z-1 qubits per store) plus a slack register of
    y0 qubits, so sum_i z_i + slack = y0 is a Hamming-weight EQUALITY.  The
    initial state is the Dicke state of weight y0 and the mixer is the
    paper's SWAP-network / XY mixer, which conserves Hamming weight — a
    clean feasible-subspace anneal.

The cost diagonal is globally rescaled to [0, 1] before exponentiation so
that layer phases never wrap; delta is always reported in unscaled cost
units.  Residual temperature: delta = <H_Q> - phi(x) >= 0, computed from the
exact statevector (no shots, no QAE).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate, RXGate, XXPlusYYGate
from qiskit.quantum_info import Statevector

from ..classical.exact import expected_value_function, q_bounds, scenario_recourse
from ..cost_tables import CostParams, all_store_tables
from ..demand_model import LatentMixtureDemand
from .hamiltonian import default_penalty_weight, penalty_diagonal
from .oracle import total_cost_grid
from .state_prep import demand_value_to_bins, n_latent_qubits


# --------------------------------------------------------------- register math
@dataclass(frozen=True)
class DQALayout:
    """Qubit layout: [demand, recourse block, latent] (little-endian)."""

    variant: str               # "penalty" | "xy"
    n_stores: int
    n_levels: int
    n_recourse: int
    y0: int
    n_latent: int

    def __post_init__(self) -> None:
        if self.variant not in ("penalty", "xy"):
            raise ValueError(f"unknown variant {self.variant!r}")

    @property
    def dem_bits(self) -> int:
        return self.n_stores * int(np.log2(self.n_levels))

    @property
    def unary_bits_per_store(self) -> int:
        return self.n_recourse - 1

    @property
    def rec_bits(self) -> int:
        if self.variant == "penalty":
            return self.n_stores * int(np.log2(self.n_recourse))
        return self.n_stores * self.unary_bits_per_store + self.y0  # unary + slack

    @property
    def n_qubits(self) -> int:
        return self.dem_bits + self.rec_bits + self.n_latent

    def recourse_qubits(self) -> list[int]:
        return list(range(self.dem_bits, self.dem_bits + self.rec_bits))

    def store_block(self, store: int) -> list[int]:
        """Store's (demand, recourse) qubits — the support of its cost term."""
        b = int(np.log2(self.n_levels))
        dem = list(range(b * store, b * (store + 1)))
        if self.variant == "penalty":
            zb = int(np.log2(self.n_recourse))
            rec = [self.dem_bits + zb * store + j for j in range(zb)]
        else:
            u = self.unary_bits_per_store
            rec = [self.dem_bits + u * store + j for j in range(u)]
        return dem + rec

    def store_diagonal(self, table: np.ndarray) -> np.ndarray:
        """Encoding-appropriate per-store cost diagonal (see ``hamiltonian``)."""
        from .hamiltonian import binary_store_diagonal, unary_store_diagonal

        if self.variant == "penalty":
            return binary_store_diagonal(table)
        return unary_store_diagonal(table, self.unary_bits_per_store)

    def decode_recourse(self, v_rec: int) -> int:
        """Recourse block value -> binary-encoded z index (for cost lookup)."""
        if self.variant == "penalty":
            return v_rec
        z_bits = int(np.log2(self.n_recourse))
        u = self.unary_bits_per_store
        v_z = 0
        for i in range(self.n_stores):
            block = (v_rec >> (u * i)) & ((1 << u) - 1)
            v_z |= bin(block).count("1") << (z_bits * i)
        return v_z


# ------------------------------------------------------------------- diagonals
def cost_diagonal(
    layout: DQALayout, tables: np.ndarray, lam: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """(annealer diagonal, reporting diagonal) over [demand, recourse block].

    The annealer diagonal includes the penalty term (variant a); the
    reporting diagonal is the true second-stage cost, used for <H_Q> so that
    delta is comparable across variants.  Both indexed v = v_xi + 2^dem*v_rec.
    """
    grid = total_cost_grid(tables, layout.n_levels, layout.n_recourse)  # [v_xi, v_z]
    n_dem = 2**layout.dem_bits
    n_rec = 2**layout.rec_bits
    v_z_of = np.array([layout.decode_recourse(v) for v in range(n_rec)])
    report = grid[:, v_z_of].T.reshape(-1)          # index v_xi + n_dem * v_rec
    if layout.variant == "penalty":
        pen = penalty_diagonal(layout.n_stores, layout.n_recourse, layout.y0, lam)
        anneal = report + np.repeat(pen[v_z_of], n_dem)
    else:
        anneal = report.copy()
    return anneal, report


# --------------------------------------------------------------- initial state
def dicke_amplitudes(n_qubits: int, weight: int) -> np.ndarray:
    """Uniform superposition of all bitstrings with the given Hamming weight.

    Functionally identical to the Bärtschi–Eidenbenz Dicke circuit (paper
    ref [57]); prepared as amplitudes since Phase 3 evaluates statevectors.
    Phase-5 gate accounting uses the known O(weight * n) circuit cost.
    """
    amps = np.zeros(2**n_qubits)
    idx = [sum(1 << b for b in bits) for bits in combinations(range(n_qubits), weight)]
    amps[idx] = 1.0 / np.sqrt(len(idx))
    return amps


def initial_state(layout: DQALayout, model: LatentMixtureDemand) -> Statevector:
    """(V_S ⊗ V_xi)|0>: correlated demand ⊗ uniform/Dicke recourse, exact."""
    # demand ⊗ latent part: sum_k sqrt(w_k) |xi(k)>|k>
    n_dem = 2**layout.dem_bits
    dem_lat = np.zeros(n_dem * 2**layout.n_latent)
    for k in range(model.n_states):
        branch = np.array([1.0])
        for i in range(model.n_stores):
            branch = np.kron(np.sqrt(model.cond_pmfs[k, i]), branch)  # store i = low bits
        dem_lat[k * n_dem : (k + 1) * n_dem] = np.sqrt(model.weights[k]) * branch
    if layout.variant == "penalty":
        rec = np.full(2**layout.rec_bits, 1.0 / np.sqrt(2**layout.rec_bits))
    else:
        rec = dicke_amplitudes(layout.rec_bits, layout.y0)
    # assemble [demand, recourse, latent]: index v_dem + n_dem*(v_rec + n_rec*k)
    full = np.einsum(
        "kd,r->krd",
        dem_lat.reshape(2**layout.n_latent, n_dem),
        rec,
    ).reshape(-1)
    return Statevector(full)


# ----------------------------------------------------------------- the anneal
def mixer_layer(layout: DQALayout, beta: float) -> QuantumCircuit:
    """U_M(beta) = exp(-i beta H_M) on the recourse block (Eq. 18 / Eq. 39).

    Sign convention: the anneal must START in the mixer's GROUND state, so
    H_M = -sum X (penalty variant; ground state |+...+>) resp.
    H_M = -sum (XX+YY) (xy variant; ground state in each Hamming sector is
    the Dicke state, by Perron-Frobenius).  Hence the negative rotation
    angles — with the opposite sign the schedule tracks the TOP state and
    the anneal anti-converges.

    The xy per-pair angle is normalized by the pair count: the pair terms do
    not commute, so each layer only Trotter-approximates exp(-i beta H_XY),
    and the per-layer error is T-independent (beta sweeps the same range for
    any T).  Unnormalized, that error saturates delta at a floor (~0.24 on
    the debug ladder) that more annealing time cannot cross; normalized, the
    layer action stays comparable to the transverse-field variant and the
    floor drops by an order of magnitude.
    """
    qc = QuantumCircuit(layout.n_qubits)
    rec = layout.recourse_qubits()
    if layout.variant == "penalty":
        for q in rec:
            qc.append(RXGate(-2.0 * beta), [q])
    else:
        pairs = list(combinations(rec, 2))       # full SWAP network
        for a, b in pairs:
            qc.append(XXPlusYYGate(-2.0 * beta / len(pairs)), [a, b])
    return qc


DEFAULT_COST_STRENGTH = 2.0
"""Relative strength of the (max-normalized) cost diagonal vs the mixer.

gamma_l = cost_strength * l / T.  At 1.0 the normalized H_Q is weak relative
to the mixer and the crossover happens very late in the schedule; 2.0-3.0
roughly halves delta at equal T on the debug ladder without phase-wrapping
(per-layer cost phases stay below ~pi).
"""


def dqa_layers_circuit(
    layout: DQALayout,
    anneal_diag: np.ndarray,
    n_layers: int,
    cost_strength: float = DEFAULT_COST_STRENGTH,
) -> QuantumCircuit:
    """The T alternating layers (without state preparation), as a circuit.

    The cost diagonal is applied per layer as one DiagonalGate over the
    [demand, recourse] block (equivalent to the per-store Z-product form —
    all terms commute; see ``hamiltonian`` for the local decomposition).
    """
    scale = float(anneal_diag.max()) or 1.0
    scaled = anneal_diag / scale
    n_dr = layout.dem_bits + layout.rec_bits
    qc = QuantumCircuit(layout.n_qubits)
    for layer in range(1, n_layers + 1):
        gamma = cost_strength * layer / n_layers
        beta = 1.0 - layer / n_layers
        qc.append(DiagonalGate(np.exp(-1j * gamma * scaled)), list(range(n_dr)))
        qc.compose(mixer_layer(layout, beta), inplace=True)
    return qc


def dqa_layers_circuit_local(
    layout: DQALayout,
    tables: np.ndarray,
    lam: float | None,
    n_layers: int,
    cost_strength: float = DEFAULT_COST_STRENGTH,
) -> QuantumCircuit:
    """The T layers with U_Q built from PER-STORE diagonals — the scalable form.

    ``dqa_layers_circuit`` synthesizes one global DiagonalGate over the whole
    demand+recourse block per layer (fine for parity tests, exponential to
    synthesize); here each layer applies one small DiagonalGate per store
    (log2 L + recourse-block qubits) plus, for the penalty variant, the
    budget-penalty diagonal on the recourse register.  All terms commute, so
    the two forms are gate-exactly equivalent (see parity test).
    """
    anneal_diag, _ = cost_diagonal(layout, tables, lam)
    scale = float(anneal_diag.max()) or 1.0
    store_diags = [layout.store_diagonal(tables[i]) / scale for i in range(layout.n_stores)]
    pen_scaled = None
    if layout.variant == "penalty":
        pen_scaled = (
            penalty_diagonal(layout.n_stores, layout.n_recourse, layout.y0, lam) / scale
        )
    qc = QuantumCircuit(layout.n_qubits)
    for layer in range(1, n_layers + 1):
        gamma = cost_strength * layer / n_layers
        beta = 1.0 - layer / n_layers
        for i in range(layout.n_stores):
            qc.append(
                DiagonalGate(np.exp(-1j * gamma * store_diags[i])), layout.store_block(i)
            )
        if pen_scaled is not None:
            qc.append(DiagonalGate(np.exp(-1j * gamma * pen_scaled)), layout.recourse_qubits())
        qc.compose(mixer_layer(layout, beta), inplace=True)
    return qc


def anneal_statevector(
    layout: DQALayout,
    model: LatentMixtureDemand,
    anneal_diag: np.ndarray,
    n_layers: int,
    cost_strength: float = DEFAULT_COST_STRENGTH,
) -> Statevector:
    """Run the anneal exactly: diagonal phases applied directly (broadcast
    over the latent register), mixers applied as gates.  Equivalent to
    evolving ``dqa_layers_circuit`` from ``initial_state`` (see parity test),
    but avoids synthesizing large DiagonalGates every layer.
    """
    sv = initial_state(layout, model)
    n_dr = 2 ** (layout.dem_bits + layout.rec_bits)
    scale = float(anneal_diag.max()) or 1.0
    layer_phases = anneal_diag / scale
    for layer in range(1, n_layers + 1):
        gamma = cost_strength * layer / n_layers
        beta = 1.0 - layer / n_layers
        data = np.asarray(sv.data).reshape(-1, n_dr)
        data = data * np.exp(-1j * gamma * layer_phases)[None, :]
        sv = Statevector(data.reshape(-1))
        sv = sv.evolve(mixer_layer(layout, beta))
    return sv


@dataclass(frozen=True)
class DQAResult:
    """Residual-temperature diagnostics of one anneal."""

    variant: str
    n_layers: int
    delta: float               # <H_Q> - phi(x), true-cost units, >= 0
    phi_exact: float
    expectation: float         # <true cost> on the annealed state
    feasible_prob: float       # probability mass on sum z_i <= y0
    scenario_overlap: np.ndarray  # P(z is an optimal recourse | scenario)
    n_qubits: int


def run_dqa(
    model: LatentMixtureDemand,
    params: CostParams,
    y0: int,
    y: tuple[int, ...],
    n_recourse: int,
    n_layers: int,
    variant: str = "penalty",
    lam: float | None = None,
    cost_strength: float = DEFAULT_COST_STRENGTH,
) -> DQAResult:
    """Anneal, then measure delta and per-scenario quality via statevector."""
    tables = all_store_tables(y, params, model.tail, model.n_levels, n_recourse)
    ql, qu = q_bounds(model, tables, y0)
    if lam is None:
        lam = default_penalty_weight(ql, qu)
    layout = DQALayout(
        variant=variant,
        n_stores=model.n_stores,
        n_levels=model.n_levels,
        n_recourse=n_recourse,
        y0=y0,
        n_latent=n_latent_qubits(model),
    )
    anneal_diag, report_diag = cost_diagonal(layout, tables, lam)
    sv = anneal_statevector(layout, model, anneal_diag, n_layers, cost_strength)
    n_dr = 2 ** (layout.dem_bits + layout.rec_bits)

    # diagnostics on the [demand, recourse] marginal (latent traced out)
    probs = np.abs(np.asarray(sv.data).reshape(-1, n_dr)) ** 2
    p_dr = probs.sum(axis=0)
    expectation = float(p_dr @ report_diag)
    phi = expected_value_function(model, tables, y0)

    n_dem = 2**layout.dem_bits
    p_mat = p_dr.reshape(-1, n_dem).T                      # [v_xi, v_rec]
    grid = total_cost_grid(tables, layout.n_levels, layout.n_recourse)
    bins = np.array(
        [
            demand_value_to_bins(v, layout.n_stores, layout.n_levels)
            for v in range(n_dem)
        ]
    )
    q_star, _ = scenario_recourse(tables, y0, bins)
    v_z_of = np.array([layout.decode_recourse(v) for v in range(2**layout.rec_bits)])
    z_sum = np.array(
        [
            sum(demand_value_to_bins(v_z, layout.n_stores, layout.n_recourse))
            for v_z in v_z_of
        ]
    )
    feasible = z_sum <= y0
    feasible_prob = float(p_mat[:, feasible].sum())
    overlap = np.empty(n_dem)
    for v_xi in range(n_dem):
        optimal = feasible & (grid[v_xi, v_z_of] <= q_star[v_xi] + 1e-9)
        p_scen = p_mat[v_xi].sum()
        overlap[v_xi] = p_mat[v_xi, optimal].sum() / p_scen if p_scen > 1e-15 else 0.0

    return DQAResult(
        variant=variant,
        n_layers=n_layers,
        delta=expectation - phi,
        phi_exact=phi,
        expectation=expectation,
        feasible_prob=feasible_prob,
        scenario_overlap=overlap,
        n_qubits=layout.n_qubits,
    )
