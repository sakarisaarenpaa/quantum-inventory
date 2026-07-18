"""Phase 5, experiment 1 — the headline economics: pooling vs correlation.

Two demand families with the SAME per-store marginal (so sweeps are not
confounded by marginal shifts), interpolated by the correlation knob rho:

- tail-heavy: a rare promo state (12% weight) where every store draws from a
  strongly upshifted pmf — genuine tail dependence, all stores spike together;
- gaussian-like: two equally likely, moderately shifted states — the same
  kind of correlation a Gaussian copula would produce.

For each family and cost set we sweep rho and record the exact optimal DC
reserve y0* and the POOLING PREMIUM (cost of banning the reserve:
min_{y0=0} o - o*), plotted against the ACHIEVED pairwise correlation.

Expectations (plan Sec. 5, exp 1): premium falls as correlation rises;
tail-heavy suppresses pooling more at EQUAL correlation ("Gaussian copulas
understate the pooling collapse", quantified on our own model).

Writes results/exp1_correlation_sweep.png/.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.classical.exact import solve
from quantum_inventory.cost_tables import CostParams
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution

RESULTS = Path(__file__).resolve().parents[1] / "results"
TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))
MARGINAL = np.array([0.40, 0.26, 0.18, 0.16])
N_STORES, TOTAL_STOCK, N_RECOURSE, Y_MAX = 3, 6, 4, 3
RHOS = np.linspace(0.0, 1.0, 11)

PROMO = np.array([0.00, 0.02, 0.23, 0.75])
FAMILIES = {
    "tail-heavy": (
        np.array([0.88, 0.12]),
        np.vstack([(MARGINAL - 0.12 * PROMO) / 0.88, PROMO]),
    ),
    "gaussian-like": (
        np.array([0.5, 0.5]),
        np.vstack(
            [
                MARGINAL - np.array([-0.30, -0.02, 0.16, 0.16]),
                MARGINAL + np.array([-0.30, -0.02, 0.16, 0.16]),
            ]
        ),
    ),
}
COST_SETS = {
    "lumpy recourse (Kd=1.0, ce=0.6)": CostParams(
        h0=0.15, h1=(0.15,) * 3, Kd=1.0, ce=0.6, p=4.0, h=0.5
    ),
    "moderate recourse (Kd=0.6, ce=0.4)": CostParams(
        h0=0.15, h1=(0.15,) * 3, Kd=0.6, ce=0.4, p=4.0, h=0.5
    ),
}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for fam, (weights, states) in FAMILIES.items():
        # marginal must match across families and rho (sanity)
        model0 = LatentMixtureDemand.from_states(weights, states, TAIL, N_STORES, 0.7)
        np.testing.assert_allclose(model0.marginal(0), MARGINAL, atol=1e-12)
        for cost_label, params in COST_SETS.items():
            for rho in RHOS:
                model = LatentMixtureDemand.from_states(
                    weights, states, TAIL, N_STORES, float(rho)
                )
                sol = solve(model, params, TOTAL_STOCK, N_RECOURSE, y_max=Y_MAX)
                no_reserve = min(c.objective for c in sol.candidates if c.y0 == 0)
                rows.append(
                    {
                        "family": fam,
                        "costs": cost_label,
                        "rho": float(rho),
                        "correlation": model.pairwise_correlation(),
                        "y0_star": sol.best.y0,
                        "y_star": "-".join(map(str, sol.best.y)),
                        "o_star": sol.best.objective,
                        "pooling_premium": no_reserve - sol.best.objective,
                    }
                )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    styles = {"tail-heavy": "tab:red", "gaussian-like": "tab:blue"}
    marks = dict(zip(COST_SETS, ["o", "s"], strict=True))
    for fam in FAMILIES:
        for cost_label in COST_SETS:
            pts = [r for r in rows if r["family"] == fam and r["costs"] == cost_label]
            corr = [r["correlation"] for r in pts]
            axes[0].step(
                corr, [r["y0_star"] for r in pts], where="mid",
                color=styles[fam], marker=marks[cost_label], ms=4,
                alpha=0.9 if "lumpy" in cost_label else 0.45,
                label=f"{fam}, {cost_label}",
            )
            axes[1].plot(
                corr, [r["pooling_premium"] for r in pts],
                color=styles[fam], marker=marks[cost_label], ms=4,
                alpha=0.9 if "lumpy" in cost_label else 0.45,
                label=f"{fam}, {cost_label}",
            )
    axes[0].set_xlabel("achieved pairwise correlation")
    axes[0].set_ylabel("optimal DC reserve $y_0^*$")
    axes[0].set_title("Risk-pooling collapse (exact solve)")
    axes[1].set_xlabel("achieved pairwise correlation")
    axes[1].set_ylabel(r"pooling premium  $\min_{y_0=0} o \;-\; o^*$")
    axes[1].set_title("Value of the central reserve vs correlation")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_correlation_sweep.png", dpi=150)

    with open(RESULTS / "exp1_correlation_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # headline numbers: premium slope per unit correlation, per family
    for cost_label in COST_SETS:
        print(f"[{cost_label}]")
        for fam in FAMILIES:
            pts = [r for r in rows if r["family"] == fam and r["costs"] == cost_label]
            slope = np.polyfit(
                [r["correlation"] for r in pts], [r["pooling_premium"] for r in pts], 1
            )[0]
            print(
                f"  {fam:14s}: premium {pts[0]['pooling_premium']:.3f} -> "
                f"{pts[-1]['pooling_premium']:.3f} (corr {pts[-1]['correlation']:.3f}); "
                f"slope {slope:+.3f}/corr; y0* {pts[0]['y0_star']} -> {pts[-1]['y0_star']}"
            )
    print(f"wrote {RESULTS / 'exp1_correlation_sweep.png'}")


if __name__ == "__main__":
    main()
