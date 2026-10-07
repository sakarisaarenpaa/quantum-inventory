"""Value of a central DC reserve as store demand becomes correlated (figure 1).

Two demand families share the same per-store marginal: "tail-heavy" (a rare
promo state in which every store spikes) and "gaussian-like" (two moderate
states). For two cost sets, sweeps rho and records the exact optimal reserve
y0* and the pooling premium (extra cost when the reserve is banned) against
the achieved pairwise correlation. Writes results/01_pooling_vs_correlation.csv.
Runs in seconds.
"""

from __future__ import annotations

import numpy as np

from _common import write_csv
from quantum_inventory.classical.exact import solve
from quantum_inventory.cost_tables import CostParams
from quantum_inventory.demand_model import LatentMixtureDemand, TailDistribution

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

    write_csv("01_pooling_vs_correlation.csv", rows)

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


if __name__ == "__main__":
    main()
