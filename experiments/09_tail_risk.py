"""Tail risk P(Q >= t): where the quantum rate advantage survives (figure 9).

Switches the estimand from expected cost to the probability that cost
exceeds a threshold t (chosen so the probability is about 2%). Measures the
RMSE of Monte Carlo and randomized QMC at N = 3 stores (baseline optimizer)
and N = 10 stores (rho = 0, tight reserve), and of IQAE with the threshold
oracle at N = 3. IQAE can't be simulated at N = 10 (43 qubits).
Writes results/09_tail_risk.csv. Takes about 40 minutes, almost all IQAE.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from _common import iqae_error_points, write_csv
from quantum_inventory.classical.exact import select_tail_threshold, solve
from quantum_inventory.classical.variance_reduction import (
    error_curve,
    estimate_tail_mc,
    estimate_tail_rqmc,
)
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand
from quantum_inventory.quantum.pipeline import build_tail_problem

MC_SIZES = [2**k for k in range(6, 16)]
N_REPS = 300
EPSILONS = [0.01, 0.005, 0.002, 0.001]
N_SEEDS = 6
TARGET_P = 0.02
N_LARGE = 10
SEED0 = 606


def large_case() -> tuple[LatentMixtureDemand, np.ndarray, int]:
    """N=10 stores, rho=0, reserve y0=2: baseline demand states and costs."""
    inst = load_instance("baseline", rho=1.0)  # at rho=1 cond_pmfs are the raw state pmfs
    model = LatentMixtureDemand.from_states(
        inst.model.weights, inst.model.cond_pmfs[:, 0, :], inst.model.tail, N_LARGE, rho=0.0
    )
    params = dataclasses.replace(inst.params, h1=(inst.params.h1[0],) * N_LARGE)
    tables = all_store_tables(
        (1,) * N_LARGE, params, model.tail, model.n_levels, inst.n_recourse
    )
    return model, tables, 2


def classical_curves(model, tables, y0, thresh, p_exact) -> dict[str, dict[int, float]]:
    def mc_fn(m, rep):
        rng = np.random.default_rng(SEED0 + rep)
        return estimate_tail_mc(model, tables, y0, thresh, m, rng).phi_hat

    def rqmc_fn(m, rep):
        return estimate_tail_rqmc(model, tables, y0, thresh, m, seed=SEED0 + 100_000 + rep).phi_hat

    return {
        "mc": error_curve(mc_fn, p_exact, MC_SIZES, N_REPS),
        "rqmc": error_curve(rqmc_fn, p_exact, MC_SIZES, N_REPS),
    }


def fit_slope(xs, ys) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def main() -> None:
    # ---- N=3, baseline at x*
    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    tables_a = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    thresh_a, p_a = select_tail_threshold(inst.model, tables_a, x.y0, TARGET_P)
    print(f"N=3 at x*=(y0={x.y0}, y={x.y}): t={thresh_a:.3f}  P(Q>=t)={p_a:.4f}")
    curves_a = classical_curves(inst.model, tables_a, x.y0, thresh_a, p_a)
    for name, c in curves_a.items():
        print(f"  N=3 {name}: slope={fit_slope(MC_SIZES, [c[m] for m in MC_SIZES]):.3f}")

    # ---- N=10, rho=0, tight reserve (classical only: 43 qubits is too many to simulate)
    model_b, tables_b, y0_b = large_case()
    thresh_b, p_b = select_tail_threshold(model_b, tables_b, y0_b, TARGET_P)
    print(f"N={N_LARGE} rho=0 y0={y0_b}: t={thresh_b:.3f}  P(Q>=t)={p_b:.4f}")
    curves_b = classical_curves(model_b, tables_b, y0_b, thresh_b, p_b)
    for name, c in curves_b.items():
        print(f"  N={N_LARGE} {name}: slope={fit_slope(MC_SIZES, [c[m] for m in MC_SIZES]):.3f}")

    # ---- measured IQAE on the tail amplitude (slowest part, needs qiskit)
    prob = build_tail_problem(
        inst.model, inst.params, x.y0, x.y, inst.n_recourse, thresh=thresh_a
    )
    assert abs(prob.a_exact - p_a) < 1e-12
    iqae = [
        (pt["mean_queries"], pt["rmse_phi"])
        for pt in iqae_error_points(prob, epsilons=EPSILONS, n_seeds=N_SEEDS)
    ]
    s_iqae = fit_slope([q for q, _ in iqae], [r for _, r in iqae])
    print(f"IQAE tail slope={s_iqae:.3f}")

    rows = [{"series": name, "n_stores": n_stores, "oracle_calls": m, "rmse_p": curve[m]}
            for n_stores, curves in [(3, curves_a), (N_LARGE, curves_b)]
            for name, curve in curves.items() for m in MC_SIZES]
    rows += [{"series": "iqae", "n_stores": 3, "oracle_calls": calls, "rmse_p": rmse}
             for calls, rmse in iqae]
    write_csv("09_tail_risk.csv", rows)


if __name__ == "__main__":
    main()
