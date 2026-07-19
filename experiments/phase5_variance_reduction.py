"""Phase 5 deliverable: strengthened classical baselines vs QAE.

Same setup as the Phase 2 money plot (baseline instance at the exact optimizer
x*), but the classical side now fields variance-reduced estimators alongside
plain MC:

  - antithetic variates (u, 1-u pairs through the inverse-CDF map),
  - control variates (separable no-recourse cost, exact E[C]),
  - randomized QMC (scrambled Sobol on the (1+N)-dim uniform cube),
  - RQMC + control variate combined.

Fair accounting: one demand sample = one oracle call for every series
(antithetic counts both halves of each pair; the control expectation is
analytic, so no pilot calls), and every series' RMSE uses the identical
protocol — N_REPS fully independent replications per sample size (fresh RNG
stream, or fresh Sobol scrambling for RQMC).

The IQAE series is read from results/phase2_money_plot.csv when present
(run phase2 first to get real data); otherwise it is regenerated, which needs
the qiskit extras and ~25 min.  All classical series run on core deps only.

Writes results/phase5_variance_reduction.png and .csv (schema: series,
oracle_calls, rmse_phi — same as phase2, IQAE rows re-emitted so the CSV is
self-contained).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.classical import variance_reduction as vr
from quantum_inventory.classical.exact import expected_value_function, solve
from quantum_inventory.classical.monte_carlo import estimate_phi
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables

RESULTS = Path(__file__).resolve().parents[1] / "results"
MC_SIZES = [2**k for k in range(6, 16)]
N_REPS = 300
SEED0 = 77


def load_or_run_iqae() -> list[tuple[float, float]]:
    """(oracle_calls, rmse_phi) IQAE points — from the phase2 CSV, else rerun."""
    csv_path = RESULTS / "phase2_money_plot.csv"
    if csv_path.exists():
        with open(csv_path, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["series"] == "iqae"]
        if rows:
            print(f"IQAE series loaded from {csv_path}")
            return [(float(r["oracle_calls"]), float(r["rmse_phi"])) for r in rows]
    print("no phase2 CSV found — rerunning IQAE (needs qiskit extras, ~25 min)")
    from phase2_money_plot import iqae_error_points
    from quantum_inventory.quantum.pipeline import build_problem

    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    prob = build_problem(inst.model, inst.params, x.y0, x.y, inst.n_recourse)
    return [(p["mean_queries"], p["rmse_phi"]) for p in iqae_error_points(prob)]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("baseline")
    model = inst.model
    sol = solve(model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    x = sol.best
    tables = all_store_tables(x.y, inst.params, model.tail, model.n_levels, inst.n_recourse)
    phi_exact = expected_value_function(model, tables, x.y0)
    y0 = x.y0
    print(f"x*=(y0={x.y0}, y={x.y})  phi={phi_exact:.4f}")

    # ---- five classical series, identical replication protocol
    def seeded(series_idx: int, rep: int) -> np.random.Generator:
        return np.random.default_rng(SEED0 + series_idx * 100_000 + rep)

    estimators = {
        "mc": lambda m, rep: estimate_phi(model, tables, y0, m, seeded(0, rep)).phi_hat,
        "antithetic": lambda m, rep: vr.estimate_phi_antithetic(
            model, tables, y0, m, seeded(1, rep)
        ).phi_hat,
        "cv": lambda m, rep: vr.estimate_phi_control_variate(
            model, tables, y0, m, seeded(2, rep)
        ).phi_hat,
        "rqmc": lambda m, rep: vr.estimate_phi_rqmc(
            model, tables, y0, m, seed=SEED0 + 300_000 + rep
        ).phi_hat,
        "rqmc_cv": lambda m, rep: vr.estimate_phi_rqmc(
            model, tables, y0, m, seed=SEED0 + 400_000 + rep, control_variate=True
        ).phi_hat,
    }
    curves: dict[str, dict[int, float]] = {}
    slopes: dict[str, float] = {}
    for name, fn in estimators.items():
        t0 = time.time()
        curves[name] = vr.error_curve(fn, phi_exact, MC_SIZES, N_REPS)
        rmses = [curves[name][m] for m in MC_SIZES]
        slopes[name] = float(np.polyfit(np.log(MC_SIZES), np.log(rmses), 1)[0])
        print(f"  {name}: slope={slopes[name]:.3f}  ({time.time() - t0:.0f}s)")

    iqae = load_or_run_iqae()

    # ---- plot
    fig, ax = plt.subplots(figsize=(7, 5))
    styles = {
        "mc": ("o-", "tab:blue", 1.0),
        "antithetic": ("v-", "tab:cyan", 0.9),
        "cv": ("^-", "tab:orange", 1.0),
        "rqmc": ("d-", "tab:red", 1.0),
        "rqmc_cv": ("*-", "tab:purple", 1.0),
    }
    for name, (fmt, color, alpha) in styles.items():
        ax.loglog(
            MC_SIZES,
            [curves[name][m] for m in MC_SIZES],
            fmt,
            color=color,
            alpha=alpha,
            label=f"{name} (slope {slopes[name]:.2f})",
        )
    qx = np.array([p[0] for p in iqae])
    qy = np.array([p[1] for p in iqae])
    s_iqae = float(np.polyfit(np.log(qx), np.log(qy), 1)[0])
    ax.loglog(qx, qy, "s-", color="tab:green", label=f"IQAE (slope {s_iqae:.2f})")
    grid = np.array([min(MC_SIZES), max(qx.max(), max(MC_SIZES))])
    anchor_h = curves["mc"][MC_SIZES[0]] * np.sqrt(MC_SIZES[0])
    ax.loglog(grid, anchor_h / np.sqrt(grid), "--", color="tab:gray", lw=1,
              label=r"$\propto M^{-1/2}$")
    anchor_l = qy[0] * qx[0]
    ax.loglog(grid, anchor_l / grid, ":", color="tab:gray", lw=1, label=r"$\propto M^{-1}$")
    ax.set_xlabel("oracle calls  (applications of $A$ / demand samples)")
    ax.set_ylabel(r"RMSE of $\hat\phi(x^*)$")
    ax.set_title("Variance-reduced classical baselines vs QAE at $x^*$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "phase5_variance_reduction.png", dpi=150)

    with open(RESULTS / "phase5_variance_reduction.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "oracle_calls", "rmse_phi"])
        for name in estimators:
            for m in MC_SIZES:
                w.writerow([name, m, curves[name][m]])
        for calls, rmse in iqae:
            w.writerow(["iqae", calls, rmse])
    for name in estimators:
        print(f"{name} slope={slopes[name]:.3f}")
    print(f"iqae slope={s_iqae:.3f}")
    print(f"wrote {RESULTS / 'phase5_variance_reduction.png'}")


if __name__ == "__main__":
    main()
