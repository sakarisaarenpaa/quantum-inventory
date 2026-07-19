"""Phase 6 deliverable: the tail-risk estimand — where the quantum rate is real.

Phase 5 showed randomized QMC classically matching IQAE's convergence rate for
the *expected* recourse cost: E[Q] is a sum of per-store costs, so its variance
lives in first-order ANOVA terms and low-discrepancy points exploit it at any
store count.  This experiment switches the estimand to the tail probability

    P(Q(x, xi) >= t),        t chosen so p is a ~2% tail,

the quantity a risk manager needs (chance constraints, VaR): an indicator over
a thin diagonal boundary — pure high-order interaction, the known failure mode
of QMC.  Control variates and antithetic pairs die on indicators too, so plain
and quasi MC are the strongest classical opponents that remain.

Two panels:
  (a) N=3 stores (baseline instance at the exact optimizer x*): measured MC,
      RQMC and measured IQAE with the threshold-indicator oracle F_thresh —
      the amplitude IS the tail probability (quantum risk analysis, Woerner &
      Egger style).
  (b) N=10 stores (rho=0, tight reserve): measured MC and RQMC — the RQMC
      edge collapses to ~1.5x.  IQAE cannot be simulated at 43 qubits; its
      panel-(a) curve is overlaid as the expected behavior because the IQAE
      query count for a target precision depends only on the amplitude, not
      on N (scenario-count independence, cf. README claim 3).

Fair accounting as in Phases 2/5: one demand sample = one application of A.
Writes results/phase6_tail_risk.png and .csv (series, n_stores, oracle_calls,
rmse_p).  Needs qiskit extras for panel (a)'s IQAE (~30 min); the classical
series run on core deps in a couple of minutes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from quantum_inventory.classical.exact import select_tail_threshold, solve
from quantum_inventory.classical.variance_reduction import (
    error_curve,
    estimate_tail_mc,
    estimate_tail_rqmc,
)
from quantum_inventory.config import DEFAULT_CONFIG, load_instance
from quantum_inventory.cost_tables import CostParams, all_store_tables
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution

RESULTS = Path(__file__).resolve().parents[1] / "results"
MC_SIZES = [2**k for k in range(6, 16)]
N_REPS = 300
EPSILONS = [0.01, 0.005, 0.002, 0.001]
N_SEEDS = 6
TARGET_P = 0.02
N_LARGE = 10
SEED0 = 606


def large_case() -> tuple[LatentMixtureDemand, np.ndarray, int]:
    """N=10 stores, rho=0, tight reserve — baseline demand states and costs."""
    with open(DEFAULT_CONFIG) as fh:
        spec = yaml.safe_load(fh)["baseline"]
    dem = spec["demand"]
    tail = TailDistribution(
        values=tuple(int(v) for v in dem["tail"]["values"]),
        probs=tuple(float(p) for p in dem["tail"]["probs"]),
    )
    model = LatentMixtureDemand.from_states(
        weights=np.asarray(dem["latent_weights"], dtype=float),
        state_pmfs=np.asarray(dem["state_pmfs"], dtype=float),
        tail=tail,
        n_stores=N_LARGE,
        rho=0.0,
    )
    costs = spec["costs"]
    params = CostParams(
        h0=float(costs["h0"]),
        h1=(float(costs["h1"][0]),) * N_LARGE,
        Kd=float(costs["Kd"]),
        ce=float(costs["ce"]),
        p=float(costs["p"]),
        h=float(costs["h"]),
    )
    tables = all_store_tables((1,) * N_LARGE, params, tail, 4, int(spec["recourse_levels"]))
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
    RESULTS.mkdir(exist_ok=True)

    # ---- panel (a): N=3, baseline at x*
    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    tables_a = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    thresh_a, p_a = select_tail_threshold(inst.model, tables_a, x.y0, TARGET_P)
    print(f"N=3 at x*=(y0={x.y0}, y={x.y}): t={thresh_a:.3f}  P(Q>=t)={p_a:.4f}")
    curves_a = classical_curves(inst.model, tables_a, x.y0, thresh_a, p_a)
    for name, c in curves_a.items():
        print(f"  N=3 {name}: slope={fit_slope(MC_SIZES, [c[m] for m in MC_SIZES]):.3f}")

    # ---- panel (b): N=10, rho=0, tight reserve (classical only — 43 qubits)
    model_b, tables_b, y0_b = large_case()
    thresh_b, p_b = select_tail_threshold(model_b, tables_b, y0_b, TARGET_P)
    print(f"N={N_LARGE} rho=0 y0={y0_b}: t={thresh_b:.3f}  P(Q>=t)={p_b:.4f}")
    curves_b = classical_curves(model_b, tables_b, y0_b, thresh_b, p_b)
    for name, c in curves_b.items():
        print(f"  N={N_LARGE} {name}: slope={fit_slope(MC_SIZES, [c[m] for m in MC_SIZES]):.3f}")

    # ---- measured IQAE on the tail amplitude (slowest part, needs qiskit)
    from phase2_money_plot import iqae_error_points
    from quantum_inventory.quantum.pipeline import build_tail_problem

    prob = build_tail_problem(
        inst.model, inst.params, x.y0, x.y, inst.n_recourse, thresh=thresh_a
    )
    assert abs(prob.a_exact - p_a) < 1e-12
    iqae = [
        (pt["mean_queries"], pt["rmse_phi"])
        for pt in iqae_error_points(prob, epsilons=EPSILONS, n_seeds=N_SEEDS)
    ]
    qx = np.array([p[0] for p in iqae])
    qy = np.array([p[1] for p in iqae])
    s_iqae = fit_slope(qx, qy)
    print(f"IQAE tail slope={s_iqae:.3f}")

    # ---- plot
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [
        (axes[0], curves_a, f"(a)  N=3 at $x^*$,  p={p_a:.3f}", True),
        (axes[1], curves_b, f"(b)  N={N_LARGE}, $\\rho=0$, tight reserve,  p={p_b:.3f}", False),
    ]
    for ax, curves, title, measured_iqae in panels:
        for name, color, marker in [("mc", "tab:blue", "o"), ("rqmc", "tab:red", "d")]:
            ys = [curves[name][m] for m in MC_SIZES]
            ax.loglog(MC_SIZES, ys, marker + "-", color=color,
                      label=f"{name} (slope {fit_slope(MC_SIZES, ys):.2f})")
        style = "s-" if measured_iqae else "s--"
        label = (f"IQAE (slope {s_iqae:.2f})" if measured_iqae
                 else "IQAE expected ($N$-independent)")
        ax.loglog(qx, qy, style, color="tab:green", alpha=1.0 if measured_iqae else 0.7,
                  label=label)
        ax.set_xlabel("oracle calls  (applications of $A$ / demand samples)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"RMSE of $\hat P(Q \geq t)$")
    fig.suptitle("Tail risk: QMC's edge collapses, the amplitude stays native to QAE")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase6_tail_risk.png", dpi=150)

    with open(RESULTS / "phase6_tail_risk.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series", "n_stores", "oracle_calls", "rmse_p"])
        for n_stores, curves in [(3, curves_a), (N_LARGE, curves_b)]:
            for name, curve in curves.items():
                for m in MC_SIZES:
                    w.writerow([name, n_stores, m, curve[m]])
        for calls, rmse in iqae:
            w.writerow(["iqae", 3, calls, rmse])
    print(f"wrote {RESULTS / 'phase6_tail_risk.png'}")


if __name__ == "__main__":
    main()
