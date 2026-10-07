"""Stronger classical baselines against QAE for the expected cost (figure 8).

Same setup as script 02, but the classical side adds antithetic variates,
control variates (the no-recourse cost, whose mean is known exactly),
randomized quasi-Monte Carlo (scrambled Sobol) and RQMC with the control
variate. Every series counts one demand sample as one oracle call and uses
300 independent replications per sample size. The IQAE series is read from
results/02_qae_vs_mc.csv (or recomputed if missing, ~25 min with qiskit).
Writes results/08_variance_reduction.csv. The classical part takes minutes.
"""

from __future__ import annotations

import time

import numpy as np

from _common import PHI_EPSILONS, RESULTS, iqae_error_points, read_csv, write_csv
from quantum_inventory.classical import variance_reduction as vr
from quantum_inventory.classical.exact import expected_value_function, solve
from quantum_inventory.classical.monte_carlo import estimate_phi
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables

MC_SIZES = [2**k for k in range(6, 16)]
N_REPS = 300
SEED0 = 77


def load_or_run_iqae() -> list[tuple[float, float]]:
    """(oracle_calls, rmse_phi) IQAE points from script 02's CSV, else rerun."""
    if (RESULTS / "02_qae_vs_mc.csv").exists():
        rows = [r for r in read_csv("02_qae_vs_mc.csv") if r["series"] == "iqae"]
        if rows:
            print("IQAE series loaded from results/02_qae_vs_mc.csv")
            return [(float(r["oracle_calls"]), float(r["rmse_phi"])) for r in rows]
    print("results/02_qae_vs_mc.csv not found; rerunning IQAE (needs qiskit, ~25 min)")
    from quantum_inventory.quantum.pipeline import build_problem

    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    prob = build_problem(inst.model, inst.params, x.y0, x.y, inst.n_recourse)
    return [(p["mean_queries"], p["rmse_phi"]) for p in iqae_error_points(prob, PHI_EPSILONS)]


def main() -> None:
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

    rows = [{"series": name, "oracle_calls": m, "rmse_phi": curves[name][m]}
            for name in estimators for m in MC_SIZES]
    rows += [{"series": "iqae", "oracle_calls": calls, "rmse_phi": rmse} for calls, rmse in iqae]
    write_csv("08_variance_reduction.csv", rows)

    s_iqae = np.polyfit(np.log([q for q, _ in iqae]), np.log([r for _, r in iqae]), 1)[0]
    for name in estimators:
        print(f"{name} slope={slopes[name]:.3f}")
    print(f"iqae slope={s_iqae:.3f}")


if __name__ == "__main__":
    main()
