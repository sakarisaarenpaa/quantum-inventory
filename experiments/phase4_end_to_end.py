"""Phase 4 deliverables: end-to-end DQA + F_sin + (IQAE) with the outer loop.

Part A — Fig.-5 analogue (baseline): o_hat(x) vs exact o(x) along the DC-
    reserve slice y0 = 0..4 (balanced store push).  Estimator is the exact
    statevector amplitude (no sampling), which isolates the two systematic
    errors: annealing residual delta and F_sin inversion bias.  The annealed
    distribution is evolved with the fast path proven gate-identical to the
    circuit (tests: local-layer parity, F_sin basis-state exactness).

Part B — M4 robustness grid (debug ladder): the FULL sampling chain
    (DQA + F_sin + IQAE) over every first-stage candidate, for a 3x3 grid of
    (rho, Kd) parameter sets.  Reports the argmin match rate against exact
    enumeration and the cost regret o(x_hat*) - o(x*) when mismatched
    (plan M4: >= 80% match or characterized failures).

Part C — full chain at baseline scale: one IQAE run at the exact optimizer
    (21 qubits).  NOTE the calibration finding: F_sin compresses the signal
    to a - 1/2 = c*phi with c = angle_budget / q_max, so phi precision is
    epsilon/c — at baseline cost scale (q_max ~ 33) a percent-level phi
    estimate needs epsilon ~ 5e-4.  We run at epsilon = 8e-3 and report the
    implied precision honestly.

Writes results/phase4_end_to_end.png/.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.classical.exact import expected_value_function, solve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams, all_store_tables, first_stage_cost
from quantum_inventory.quantum.dqa import DQALayout, anneal_statevector, cost_diagonal
from quantum_inventory.quantum.oracle import sin_oracle_calibration, total_cost_grid
from quantum_inventory.quantum.pipeline import balanced_push, optimize_first_stage
from quantum_inventory.quantum.state_prep import n_latent_qubits

RESULTS = Path(__file__).resolve().parents[1] / "results"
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
    RESULTS.mkdir(exist_ok=True)
    rows = []

    # ---------------- Part A: baseline Fig.-5 slice ----------------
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
    from quantum_inventory.quantum.pipeline import build_dqa_sin_problem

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

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    y0s = [p["y0"] for p in slice_pts]
    axes[0].plot(y0s, [p["o_exact"] for p in slice_pts], "o-", label="exact $o(x)$")
    axes[0].plot(y0s, [p["o_anneal"] for p in slice_pts], "^--",
                 label=r"$f + \langle H_Q\rangle$ (annealing error only)")
    axes[0].plot(y0s, [p["o_hat"] for p in slice_pts], "s-",
                 label=r"$\hat o(x)$ (DQA + $F_{\sin}$, corrected)")
    axes[0].axvline(exact_arg, color="tab:gray", lw=0.8)
    axes[0].scatter([est_arg], [min(p["o_hat"] for p in slice_pts)], marker="*",
                    s=180, color="tab:red", zorder=5, label=r"estimated argmin")
    axes[0].set_xlabel("DC reserve $y_0$ (balanced store push)")
    axes[0].set_ylabel("objective")
    axes[0].set_title(f"Fig.-5 analogue, baseline, T={T_LAYERS} (statevector)")
    axes[0].legend(fontsize=8)

    im = axes[1].imshow(regret_grid, cmap="Reds", vmin=0,
                        aspect="auto", origin="lower")
    for i in range(len(RHO_GRID)):
        for j in range(len(KD_GRID)):
            axes[1].text(j, i, "match" if match_grid[i, j] else
                         f"miss\n+{regret_grid[i, j]:.3f}",
                         ha="center", va="center", fontsize=9)
    axes[1].set_xticks(range(len(KD_GRID)), [f"$K_d$={k}" for k in KD_GRID])
    axes[1].set_yticks(range(len(RHO_GRID)), [f"$\\rho$={r}" for r in RHO_GRID])
    axes[1].set_title(
        f"Full IQAE chain argmin vs exact (debug ladder): {match_rate:.0%} match"
    )
    fig.colorbar(im, ax=axes[1], label="regret $o(\\hat x^*) - o(x^*)$")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase4_end_to_end.png", dpi=150)

    with open(RESULTS / "phase4_end_to_end.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {RESULTS / 'phase4_end_to_end.png'}")


if __name__ == "__main__":
    main()
