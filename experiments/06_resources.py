"""Gate and qubit costs, measured at small N and extrapolated to 1,000 stores (figure 6).

Part 1 transpiles the demand loader V_xi for N = 2..8 stores and K = 2, 4, 8
market states, plus one annealing layer, the Dicke preparation and the F_sin
oracle, and counts CX gates. It checks that loading correlated demand grows
linearly in N, never with the L^N scenario count. Part 2 uses the closed-form
model in quantum/resources.py to extrapolate qubits and CX counts to
N = 1,000. Writes results/06_gate_counts.csv and
results/06_resource_extrapolation.csv. Takes a minute or two.
"""

from __future__ import annotations

import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation

from _common import write_csv
from quantum_inventory.cost_tables import CostParams, all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution
from quantum_inventory.quantum.dqa import DQALayout, dicke_amplitudes, dqa_layers_circuit_local
from quantum_inventory.quantum.oracle import f_sin_circuit, sin_oracle_calibration
from quantum_inventory.quantum.resources import ResourceParams, estimate
from quantum_inventory.quantum.state_prep import v_xi

TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))
QUIET = np.array([0.75, 0.20, 0.05, 0.00])
PROMO = np.array([0.02, 0.08, 0.30, 0.60])
NS = [3, 10, 50, 100, 500, 1000]


def make_model(n_stores: int, n_states: int, rho: float = 0.7) -> LatentMixtureDemand:
    ts = np.linspace(0.0, 1.0, n_states)
    states = np.array([(1 - t) * QUIET + t * PROMO for t in ts])
    weights = np.full(n_states, 1.0 / n_states)
    return LatentMixtureDemand.from_states(weights, states, TAIL, n_stores, rho)


def cx_count(circ) -> tuple[int, int]:
    flat = transpile(circ, basis_gates=["u", "cx"], optimization_level=0)
    ops = flat.count_ops()
    return int(ops.get("cx", 0)), int(ops.get("u", 0))


def measured_gate_counts() -> None:
    """Transpiled CX counts of V_xi vs (N, K) and of the other components vs N."""
    rows = []

    # ---- V_xi cost vs N and K
    for n_states in (2, 4, 8):
        for n_stores in (2, 3, 4, 6, 8):
            t0 = time.time()
            cx, u1 = cx_count(v_xi(make_model(n_stores, n_states)))
            rows.append({"component": "V_xi", "n_stores": n_stores, "n_states": n_states,
                         "cx": cx, "u": u1})
            print(f"V_xi N={n_stores} K={n_states}: cx={cx} u={u1} "
                  f"({time.time() - t0:.1f}s)")

    # ---- other components at K=4, growing N (xy layout, y0 = ceil(N/3))
    for n_stores in (2, 3, 4, 6):
        y0 = -(-n_stores // 3)
        y = tuple([1] * n_stores)
        params = CostParams(h0=0.15, h1=(0.15,) * n_stores, Kd=1.0, ce=0.6, p=4.0, h=0.5)
        tables = all_store_tables(y, params, TAIL, 4, 4)
        layout = DQALayout(variant="xy", n_stores=n_stores, n_levels=4, n_recourse=4,
                           y0=y0, n_latent=2)
        cx_layer, _ = cx_count(dqa_layers_circuit_local(layout, tables, None, n_layers=1))
        dicke_qc = QuantumCircuit(layout.rec_bits)
        dicke_qc.append(
            StatePreparation(dicke_amplitudes(layout.rec_bits, y0)), range(layout.rec_bits)
        )
        cx_dicke, _ = cx_count(dicke_qc)
        oracle = sin_oracle_calibration(50.0, 0.5)
        n_sys = layout.n_qubits + 1
        cx_fsin, _ = cx_count(
            f_sin_circuit([layout.store_diagonal(tables[i]) for i in range(n_stores)],
                          [layout.store_block(i) for i in range(n_stores)],
                          n_sys, n_sys - 1, oracle)
        )
        for comp, cx in (("DQA_layer", cx_layer), ("Dicke_isometry", cx_dicke),
                         ("F_sin", cx_fsin)):
            rows.append({"component": comp, "n_stores": n_stores, "n_states": 4,
                         "cx": cx, "u": ""})
        print(f"components N={n_stores}: layer={cx_layer} dicke={cx_dicke} fsin={cx_fsin}")

    # ---- linear-in-N fit per K (per-loader cost grows with log2 K controls)
    vxi = [r for r in rows if r["component"] == "V_xi"]
    for n_states in (2, 4, 8):
        pts = [r for r in vxi if r["n_states"] == n_states]
        ns = np.array([r["n_stores"] for r in pts])
        cxs = np.array([r["cx"] for r in pts])
        slope, intercept = np.polyfit(ns, cxs, 1)
        resid = np.abs(cxs - (slope * ns + intercept)).max() / cxs.max()
        print(f"V_xi K={n_states}: CX ~ {slope:.0f}*N (rel resid {resid:.2%}); "
              f"{slope / n_states:.0f} CX per conditional loader")
    write_csv("06_gate_counts.csv", rows)


def extrapolate() -> None:
    """Closed-form resource model from quantum.resources, N = 3..1000."""
    rows = []
    print(f"{'N':>5} {'qubits':>7} {'n_y':>6} {'T_poly':>10} {'M':>6} "
          f"{'CX/eval poly(full)':>18} {'poly(ring)':>12} {'worst-case':>12}")
    for n in NS:
        full = estimate(n, mixer="full")
        ring = estimate(n, mixer="ring")
        rows.append({
            "n_stores": n, "qubits": full.qubits, "n_y": full.n_y, "y0": full.y0,
            "cx_state_prep": full.cx_state_prep, "cx_per_layer_full": full.cx_per_layer,
            "cx_per_layer_ring": ring.cx_per_layer, "layers_poly": full.layers_poly,
            "layers_worst": full.layers_worst, "grover_apps": full.grover_apps,
            "cx_total_poly_full": full.cx_total_poly,
            "cx_total_poly_ring": ring.cx_total_poly,
            "cx_total_worst_full": full.cx_total_worst,
        })
        print(f"{n:>5} {full.qubits:>7} {full.n_y:>6} {full.layers_poly:>10.2e} "
              f"{full.grover_apps:>6.0f} {full.cx_total_poly:>18.2e} "
              f"{ring.cx_total_poly:>12.2e} {full.cx_total_worst:>12.2e}")

    p = ResourceParams()
    signal = p.angle_budget * p.phi_per_store / p.q_store_max
    print(f"\nGrover applications M = {estimate(3).grover_apps:.0f} for 1% relative phi"
          f" precision — independent of N and |Omega| (F_sin signal constant "
          f"c*phi/N = {signal:.4f}).")
    print("Reference: ~7.5e3 logical qubits, T-depth 4.6e7 for the derivative-"
          "pricing QAE analogue (paper ref [51]).")
    print("Caveat: T must be budgeted for the largest candidate's "
          "recourse register (delta is x-dependent).")
    write_csv("06_resource_extrapolation.csv", rows)


def main() -> None:
    measured_gate_counts()
    extrapolate()


if __name__ == "__main__":
    main()
