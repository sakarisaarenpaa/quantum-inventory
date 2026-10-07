"""QAE vs Monte Carlo convergence for the expected cost (figure 2).

At the exact optimizer x* of the baseline instance, measures the RMSE of
phi_hat against oracle calls for iterative QAE (several precision targets,
6 seeds each) and for classical Monte Carlo with exact recourse per sample
(one sample counts as one oracle call). Writes results/02_qae_vs_mc.csv.
Takes about 25 minutes, almost all of it IQAE.
"""

from __future__ import annotations

import numpy as np

from _common import PHI_EPSILONS, iqae_error_points, write_csv
from quantum_inventory.classical.exact import solve
from quantum_inventory.classical.monte_carlo import error_curve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.quantum.pipeline import build_problem

MC_SIZES = [2**k for k in range(6, 16)]


def main() -> None:
    inst = load_instance("baseline")
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    x = sol.best
    prob = build_problem(inst.model, inst.params, x.y0, x.y, inst.n_recourse)
    print(
        f"x*=(y0={x.y0}, y={x.y})  phi={prob.phi_exact:.4f}  a={prob.a_exact:.4f}  "
        f"bounds=({prob.ql:.3f}, {prob.qu:.3f})"
    )

    # ---- IQAE error vs oracle calls
    iqae_pts = iqae_error_points(prob, PHI_EPSILONS)

    # ---- classical MC baseline, same phi units
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    rng = np.random.default_rng(77)
    mc = error_curve(inst.model, tables, x.y0, prob.phi_exact, MC_SIZES, n_reps=300, rng=rng)

    rows = [{"series": "iqae", "oracle_calls": p["mean_queries"], "rmse_phi": p["rmse_phi"]}
            for p in iqae_pts]
    rows += [{"series": "mc", "oracle_calls": m, "rmse_phi": mc[m]} for m in MC_SIZES]
    write_csv("02_qae_vs_mc.csv", rows)

    qx = [p["mean_queries"] for p in iqae_pts]
    qy = [p["rmse_phi"] for p in iqae_pts]
    s_iqae = np.polyfit(np.log(qx), np.log(qy), 1)[0]
    s_mc = np.polyfit(np.log(MC_SIZES), np.log([mc[m] for m in MC_SIZES]), 1)[0]
    print(f"IQAE slope={s_iqae:.3f} (theory -1), MC slope={s_mc:.3f} (theory -0.5)")


if __name__ == "__main__":
    main()
