"""Phase 1 deliverable: Monte Carlo error-vs-samples curve (1/sqrt(M) line).

Writes results/phase1_mc_error.png: RMSE of the MC estimate of phi(x) vs
sample count, with the fitted power law.  This is the classical reference
curve the Phase-2 QAE error curve (1/M) will be overlaid on.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.classical.exact import expected_value_function, solve
from quantum_inventory.classical.monte_carlo import error_curve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("baseline")
    sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
    x = sol.best  # evaluate the estimator at the exact optimizer
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    phi_exact = expected_value_function(inst.model, tables, x.y0)

    sizes = [2**k for k in range(4, 15)]
    rng = np.random.default_rng(2026)
    curve = error_curve(inst.model, tables, x.y0, phi_exact, sizes, n_reps=300, rng=rng)

    rmse = np.array([curve[m] for m in sizes])
    slope, intercept = np.polyfit(np.log(sizes), np.log(rmse), 1)
    print(f"x*=(y0={x.y0}, y={x.y})  phi={phi_exact:.4f}  fitted slope={slope:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(sizes, rmse, "o-", label="MC RMSE (exact recourse per sample)")
    ax.loglog(
        sizes,
        np.exp(intercept) * np.asarray(sizes, dtype=float) ** slope,
        "--",
        label=f"fit: slope {slope:.2f} (theory -0.5)",
    )
    ax.set_xlabel("samples $M$")
    ax.set_ylabel(r"RMSE of $\hat\phi(x^*)$")
    ax.set_title("Classical Monte Carlo baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "phase1_mc_error.png", dpi=150)
    print(f"wrote {RESULTS / 'phase1_mc_error.png'}")


if __name__ == "__main__":
    main()
