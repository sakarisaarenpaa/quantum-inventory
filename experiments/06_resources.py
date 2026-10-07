"""Phase 5, experiment 2 — state-preparation accounting (Herbert critique).

Measures the transpiled CX/1q-gate cost of the structured correlated loader
V_xi as stores N and latent states K grow, and compares it against every
other circuit component at matched size (Dicke prep, one DQA layer, F_sin).

Hypothesis under test: economically interesting correlation structure loads
in O(N * K) small conditional loaders — LINEAR, not exponential in the
scenario count L**N — so state preparation does NOT dominate the circuit;
the annealing layers do.

Writes results/exp2_stateprep_cost.png/.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation

from quantum_inventory.cost_tables import CostParams, all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution
from quantum_inventory.quantum.dqa import DQALayout, dicke_amplitudes, dqa_layers_circuit_local
from quantum_inventory.quantum.oracle import f_sin_circuit, sin_oracle_calibration
from quantum_inventory.quantum.state_prep import v_xi

RESULTS = Path(__file__).resolve().parents[1] / "results"
TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))
QUIET = np.array([0.75, 0.20, 0.05, 0.00])
PROMO = np.array([0.02, 0.08, 0.30, 0.60])


def make_model(n_stores: int, n_states: int, rho: float = 0.7) -> LatentMixtureDemand:
    ts = np.linspace(0.0, 1.0, n_states)
    states = np.array([(1 - t) * QUIET + t * PROMO for t in ts])
    weights = np.full(n_states, 1.0 / n_states)
    return LatentMixtureDemand.from_states(weights, states, TAIL, n_stores, rho)


def cx_count(circ) -> tuple[int, int]:
    flat = transpile(circ, basis_gates=["u", "cx"], optimization_level=0)
    ops = flat.count_ops()
    return int(ops.get("cx", 0)), int(ops.get("u", 0))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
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
    per_loader = {}
    for n_states in (2, 4, 8):
        pts = [r for r in vxi if r["n_states"] == n_states]
        ns = np.array([r["n_stores"] for r in pts])
        cxs = np.array([r["cx"] for r in pts])
        slope, intercept = np.polyfit(ns, cxs, 1)
        resid = np.abs(cxs - (slope * ns + intercept)).max() / cxs.max()
        per_loader[n_states] = slope / n_states
        print(f"V_xi K={n_states}: CX ~ {slope:.0f}*N (rel resid {resid:.2%}); "
              f"{slope / n_states:.0f} CX per conditional loader")
    slope = np.mean([per_loader[k] * k for k in per_loader])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for n_states, color in ((2, "tab:blue"), (4, "tab:orange"), (8, "tab:red")):
        pts = [r for r in vxi if r["n_states"] == n_states]
        axes[0].plot([r["n_stores"] for r in pts], [r["cx"] for r in pts], "o-",
                     color=color, label=f"K={n_states}")
    axes[0].set_xlabel("stores $N$")
    axes[0].set_ylabel("CX gates")
    axes[0].set_title(
        "V_xi loader: linear in $N$ at each $K$ (per-loader cost ~ $\\log_2 K$ "
        "controls) — never $L^N$"
    )
    axes[0].legend()

    comps = ["V_xi", "Dicke_isometry", "F_sin", "DQA_layer"]
    for comp, color in zip(comps, ["tab:green", "tab:purple", "tab:brown", "tab:gray"],
                           strict=True):
        pts = [r for r in rows if r["component"] == comp and r["n_states"] == 4
               and r["n_stores"] in (2, 3, 4, 6)]
        axes[1].semilogy([r["n_stores"] for r in pts], [r["cx"] for r in pts], "s-",
                         color=color, label=comp)
    axes[1].set_xlabel("stores $N$ (K=4)")
    axes[1].set_ylabel("CX gates (log)")
    axes[1].set_title("Per-component cost (one DQA layer shown; T multiplies it)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_stateprep_cost.png", dpi=150)

    with open(RESULTS / "exp2_stateprep_cost.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {RESULTS / 'exp2_stateprep_cost.png'}")


if __name__ == "__main__":
    main()
