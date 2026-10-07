"""Exact objective surface o(x) and the optimal DC reserve for several rho.

Solves the baseline instance by full enumeration at rho = 0, 0.25, ..., 1 and
prints the optimizer at each. Writes every candidate's exact cost to
results/00_exact_surface.csv. No figure; runs in seconds.
"""

from __future__ import annotations

from _common import write_csv
from quantum_inventory.classical.exact import solve
from quantum_inventory.config import load_instance

RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    rows = []
    for rho in RHOS:
        inst = load_instance("baseline", rho=rho)
        sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
        for c in sol.candidates:
            rows.append(
                {
                    "rho": rho,
                    "y0": c.y0,
                    "y": "-".join(map(str, c.y)),
                    "first_stage": f"{c.first_stage:.6f}",
                    "phi": f"{c.phi:.6f}",
                    "objective": f"{c.objective:.6f}",
                    "is_best": c == sol.best,
                }
            )
        print(
            f"rho={rho:.2f}  corr={inst.model.pairwise_correlation():.3f}  "
            f"x*=(y0={sol.best.y0}, y={sol.best.y})  o(x*)={sol.best.objective:.4f}"
        )

    write_csv("00_exact_surface.csv", rows)


if __name__ == "__main__":
    main()
