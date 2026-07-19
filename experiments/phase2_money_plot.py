"""Phase 2 deliverable: the money plot — QAE O(1/M) vs Monte Carlo O(1/sqrt M).

On the baseline instance at the exact optimizer x*, plots RMSE of phi-hat
against the number of oracle calls (applications of A) for:

  - IQAE (practical estimator, several epsilon targets, replicated seeds),
  - the Phase-1 classical MC baseline (exact recourse per sample; one sample
    = one 'oracle call' for a fair x-axis),
  - the analytic Bernoulli sampling limit sqrt(a(1-a)/M)*(qu-ql), i.e.
    measuring the ancilla of the same wavefunction M times.

Honesty note (plan pitfall 8): at this scale exact enumeration beats both;
the claim is the convergence-RATE separation, not instance-level speed.

Writes results/phase2_money_plot.png and results/phase2_money_plot.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.classical.exact import solve
from quantum_inventory.classical.monte_carlo import error_curve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.quantum.estimators import run_iqae
from quantum_inventory.quantum.pipeline import build_problem

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPSILONS = [0.05, 0.02, 0.01, 0.005]
N_SEEDS = 6
MC_SIZES = [2**k for k in range(6, 16)]


def iqae_error_points(prob, epsilons=EPSILONS, n_seeds=N_SEEDS, shots=100) -> list[dict]:
    """IQAE RMSE vs oracle calls, one point per epsilon target (seed-replicated)."""
    pts = []
    for eps in epsilons:
        errs, queries = [], []
        for seed in range(n_seeds):
            t0 = time.time()
            out = run_iqae(prob, epsilon_target=eps, shots=shots, seed=1000 + seed)
            errs.append(out.phi_hat - prob.phi_exact)
            queries.append(out.oracle_queries)
            print(
                f"  eps={eps} seed={seed}: err={errs[-1]:+.4f} "
                f"queries={queries[-1]} ({time.time() - t0:.0f}s)"
            )
        pts.append(
            {
                "epsilon": eps,
                "mean_queries": float(np.mean(queries)),
                "rmse_phi": float(np.sqrt(np.mean(np.square(errs)))),
            }
        )
    return pts


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("baseline")
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    x = sol.best
    prob = build_problem(inst.model, inst.params, x.y0, x.y, inst.n_recourse)
    span = prob.qu - prob.ql
    print(
        f"x*=(y0={x.y0}, y={x.y})  phi={prob.phi_exact:.4f}  a={prob.a_exact:.4f}  "
        f"bounds=({prob.ql:.3f}, {prob.qu:.3f})"
    )

    # ---- IQAE error vs oracle calls
    iqae_pts = iqae_error_points(prob)

    # ---- classical MC baseline (Phase 1), same phi units
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    rng = np.random.default_rng(77)
    mc = error_curve(inst.model, tables, x.y0, prob.phi_exact, MC_SIZES, n_reps=300, rng=rng)

    # ---- plot
    fig, ax = plt.subplots(figsize=(7, 5))
    qx = np.array([p["mean_queries"] for p in iqae_pts])
    qy = np.array([p["rmse_phi"] for p in iqae_pts])
    ax.loglog(qx, qy, "s-", color="tab:green", label="IQAE (this work)")
    ax.loglog(MC_SIZES, [mc[m] for m in MC_SIZES], "o-", color="tab:blue",
              label="classical MC, exact recourse per sample")
    grid = np.array([min(MC_SIZES), max(qx.max(), max(MC_SIZES))])
    bern = span * np.sqrt(prob.a_exact * (1 - prob.a_exact))
    ax.loglog(grid, bern / np.sqrt(grid), "--", color="tab:gray",
              label=r"ancilla sampling limit $\propto M^{-1/2}$")
    anchor = qy[0] * qx[0]
    ax.loglog(grid, anchor / grid, ":", color="tab:green", label=r"$\propto M^{-1}$")
    s_iqae = np.polyfit(np.log(qx), np.log(qy), 1)[0]
    s_mc = np.polyfit(np.log(MC_SIZES), np.log([mc[m] for m in MC_SIZES]), 1)[0]
    ax.set_xlabel("oracle calls  (applications of $A$ / demand samples)")
    ax.set_ylabel(r"RMSE of $\hat\phi(x^*)$")
    ax.set_title(
        f"Convergence-rate separation at $x^*$: IQAE slope {s_iqae:.2f}, MC slope {s_mc:.2f}"
    )
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "phase2_money_plot.png", dpi=150)

    with open(RESULTS / "phase2_money_plot.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "oracle_calls", "rmse_phi"])
        for p in iqae_pts:
            w.writerow(["iqae", p["mean_queries"], p["rmse_phi"]])
        for m in MC_SIZES:
            w.writerow(["mc", m, mc[m]])
    print(f"IQAE slope={s_iqae:.3f} (theory -1), MC slope={s_mc:.3f} (theory -0.5)")
    print(f"wrote {RESULTS / 'phase2_money_plot.png'}")


if __name__ == "__main__":
    main()
