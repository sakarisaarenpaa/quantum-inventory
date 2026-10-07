"""The full quantum pipeline inside the outer optimization loop (figure 5).

Part A: on the baseline instance, estimates the objective along the DC
reserve slice y0 = 0..4 from the exact annealed statevector (no sampling), to
isolate the annealing and oracle biases. Part B: on the debug instance, runs
the full sampling chain (annealer + oracle + IQAE) over every candidate for a
3x3 grid of (rho, Kd) and checks whether the estimated argmin matches the
exact one. Part C: one full-chain IQAE run at the baseline optimizer.
Writes results/05_end_to_end.csv. Takes about 30 minutes.
"""

from __future__ import annotations

import time

import numpy as np

from _common import write_csv
from quantum_inventory.classical.exact import expected_value_function, solve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams, all_store_tables, first_stage_cost
from quantum_inventory.quantum.dqa import DQALayout, anneal_statevector, cost_diagonal
from quantum_inventory.quantum.oracle import sin_oracle_calibration, total_cost_grid
from quantum_inventory.quantum.pipeline import (
    balanced_push,
    build_dqa_sin_problem,
    optimize_first_stage,
)
from quantum_inventory.quantum.state_prep import n_latent_qubits

T_LAYERS = 64
ANGLE_BUDGET = 0.5
RHO_GRID = [0.0, 0.4, 0.8]
KD_GRID = [0.0, 0.6, 1.2]


def statevector_phi_estimate(model, params, y0, y, n_recourse):
    """(delta, phi_sin_raw, phi_sin_corr) from the fast-path annealed state."""
    tables = all_store_tables(y, params, model.tail, model.n_levels, n_recourse)
    layout = DQALayout(
        variant="xy", n_stores=model.n_stores, n_levels=model.n_levels,
        n_recourse=n_recourse, y0=y0, n_latent=n_latent_qubits(model),
    )
    anneal_diag, report_diag = cost_diagonal(layout, tables, None)
    sv = anneal_statevector(layout, model, anneal_diag, T_LAYERS)
    n_dr = 2 ** (layout.dem_bits + layout.rec_bits)
    p_dr = (np.abs(np.asarray(sv.data).reshape(-1, n_dr)) ** 2).sum(axis=0)
    phi = expected_value_function(model, tables, y0)
    grid = total_cost_grid(tables, model.n_levels, n_recourse)
    oracle = sin_oracle_calibration(float(grid.max()), ANGLE_BUDGET)
    a = float(p_dr @ oracle.a_of_q(report_diag))
    raw, corr = oracle.invert(a)
    return float(p_dr @ report_diag - phi), raw, corr, phi, oracle


def main() -> None:
    rows = []

    # ---------------- Part A: baseline y0 slice ----------------
    inst = load_instance("baseline")
    slice_pts = []
    for y0 in range(0, 5):
        y = balanced_push(inst.total_stock - y0, 3, 3)
        if y is None:
            continue
        t0 = time.time()
        delta, raw, corr, phi, _ = statevector_phi_estimate(
            inst.model, inst.params, y0, y, inst.n_recourse
        )
        f = first_stage_cost(y0, y, inst.params)
        slice_pts.append({"y0": y0, "y": y, "o_exact": f + phi, "o_hat": f + corr,
                          "o_anneal": f + phi + delta, "delta": delta})
        rows.append({"part": "A_baseline_slice", "rho": 0.5, "Kd": inst.params.Kd,
                     "y0": y0, "y": "-".join(map(str, y)), "o_exact": f + phi,
                     "phi_exact": phi, "delta_anneal": delta, "phi_sin_raw": raw,
                     "phi_sin_corr": corr, "o_hat": f + corr, "oracle_queries": 0})
        print(f"A: y0={y0} y={y}: o={f + phi:.4f} o_hat={f + corr:.4f} "
              f"delta={delta:.4f} ({time.time() - t0:.0f}s)")
    exact_arg = min(slice_pts, key=lambda r: r["o_exact"])["y0"]
    est_arg = min(slice_pts, key=lambda r: r["o_hat"])["y0"]
    print(f"A: exact argmin y0*={exact_arg}, estimated y0*={est_arg}")

    # ---------------- Part B: debug-ladder robustness grid ----------------
    dbg = load_instance("debug_small")
    candidates = [(2, (0, 0)), (1, (1, 0)), (1, (0, 1)), (0, (1, 1)),
                  (0, (2, 0)), (0, (0, 2))]
    match_grid = np.zeros((len(RHO_GRID), len(KD_GRID)))
    regret_grid = np.zeros_like(match_grid)
    for i, rho in enumerate(RHO_GRID):
        for j, kd in enumerate(KD_GRID):
            model = load_instance("debug_small", rho=rho).model
            params = CostParams(h0=dbg.params.h0, h1=dbg.params.h1, Kd=kd,
                                ce=dbg.params.ce, p=dbg.params.p, h=dbg.params.h)
            t0 = time.time()
            records = optimize_first_stage(
                model, params, dbg.total_stock, dbg.n_recourse, T_LAYERS,
                candidates=candidates, estimator="iqae",
                iqae_epsilon=0.01, iqae_shots=100, seed=int(97 * i + 13 * j),
            )
            best_hat = min(records, key=lambda r: r.o_hat)
            best_exact = min(records, key=lambda r: r.o_exact)
            match = (best_hat.y0, best_hat.y) == (best_exact.y0, best_exact.y)
            regret = best_hat.o_exact - best_exact.o_exact
            match_grid[i, j] = match
            regret_grid[i, j] = regret
            for r in records:
                rows.append({"part": "B_debug_grid", "rho": rho, "Kd": kd,
                             "y0": r.y0, "y": "-".join(map(str, r.y)),
                             "o_exact": r.o_exact, "phi_exact": r.phi_exact,
                             "delta_anneal": "", "phi_sin_raw": r.phi_hat_raw,
                             "phi_sin_corr": r.phi_hat, "o_hat": r.o_hat,
                             "oracle_queries": r.oracle_queries})
            print(f"B: rho={rho} Kd={kd}: argmin {'MATCH' if match else 'MISS'} "
                  f"(x_hat=({best_hat.y0},{best_hat.y}), regret={regret:.4f}) "
                  f"({time.time() - t0:.0f}s)")
    match_rate = match_grid.mean()
    print(f"B: argmin match rate = {match_rate:.0%}, max regret = {regret_grid.max():.4f}")

    # ---------------- Part C: full chain at baseline x* ----------------
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    x = sol.best
    t0 = time.time()
    recs = optimize_first_stage(
        inst.model, inst.params, inst.total_stock, inst.n_recourse, 32,
        candidates=[(x.y0, x.y)], estimator="iqae",
        iqae_epsilon=0.008, iqae_shots=50, seed=5,
    )
    r = recs[0]
    c = build_dqa_sin_problem(inst.model, inst.params, x.y0, x.y,
                              inst.n_recourse, 1).oracle.c
    print(f"C: baseline x*=(y0={x.y0}, y={x.y}) IQAE phi_hat={r.phi_hat:.3f} "
          f"(exact {r.phi_exact:.3f}), queries={r.oracle_queries}, "
          f"phi precision ~ eps/c = {0.008 / c:.2f} ({time.time() - t0:.0f}s)")
    rows.append({"part": "C_baseline_full_chain", "rho": 0.5, "Kd": inst.params.Kd,
                 "y0": r.y0, "y": "-".join(map(str, r.y)), "o_exact": r.o_exact,
                 "phi_exact": r.phi_exact, "delta_anneal": "",
                 "phi_sin_raw": r.phi_hat_raw, "phi_sin_corr": r.phi_hat,
                 "o_hat": r.o_hat, "oracle_queries": r.oracle_queries})

    write_csv("05_end_to_end.csv", rows)


if __name__ == "__main__":
    main()
