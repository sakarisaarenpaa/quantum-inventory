"""Phase 0 deliverable: exact objective surface o(x) and optimizer per rho.

Writes results/phase0_surface.csv and results/phase0_surface.png: the exact
o(x) for every feasible allocation at several correlation levels, plus the
optimal DC reserve y0* vs rho (the risk-pooling collapse preview).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_inventory.classical.exact import solve
from quantum_inventory.config import load_instance

RESULTS = Path(__file__).resolve().parents[1] / "results"
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    best_y0 = []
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
        best_y0.append(sol.best.y0)
        print(
            f"rho={rho:.2f}  corr={inst.model.pairwise_correlation():.3f}  "
            f"x*=(y0={sol.best.y0}, y={sol.best.y})  o(x*)={sol.best.objective:.4f}"
        )

    csv_path = RESULTS / "phase0_surface.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for rho in RHOS:
        pts = sorted(
            {(int(r["y0"]), float(r["objective"])) for r in rows if r["rho"] == rho},
        )
        # lower envelope of o(x) per DC reserve level
        env: dict[int, float] = {}
        for y0, obj in pts:
            env[y0] = min(env.get(y0, float("inf")), obj)
        axes[0].plot(list(env), list(env.values()), marker="o", label=f"rho={rho}")
    axes[0].set_xlabel("DC reserve $y_0$")
    axes[0].set_ylabel("best exact $o(x)$ at that $y_0$")
    axes[0].set_title("Exact objective envelope vs DC reserve")
    axes[0].legend()

    axes[1].plot(RHOS, best_y0, marker="s", color="tab:red")
    axes[1].set_xlabel(r"correlation knob $\rho$")
    axes[1].set_ylabel("optimal DC reserve $y_0^*$")
    axes[1].set_title("Risk pooling vs demand correlation")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase0_surface.png", dpi=150)
    print(f"wrote {csv_path} and {RESULTS / 'phase0_surface.png'}")


if __name__ == "__main__":
    main()
