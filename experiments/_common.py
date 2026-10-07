"""Helpers shared by the experiment scripts and plot_figures.py."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"

# IQAE precision targets for the expected-cost comparison (scripts 02 and 08).
PHI_EPSILONS = [0.05, 0.02, 0.01, 0.005]


def write_csv(name: str, rows: list[dict], fieldnames: list[str] | None = None) -> Path:
    """Write ``rows`` to ``results/<name>``; header defaults to the first row's keys.

    Pass ``fieldnames`` when rows have different keys; missing cells are blank.
    """
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(RESULTS.parent)}")
    return path


def read_csv(name: str) -> list[dict]:
    """Rows of ``results/<name>`` as dicts of strings."""
    with open(RESULTS / name) as fh:
        return list(csv.DictReader(fh))


def iqae_error_points(prob, epsilons, n_seeds: int = 6, shots: int = 100) -> list[dict]:
    """IQAE RMSE of phi_hat vs mean oracle calls, one point per epsilon target."""
    from quantum_inventory.quantum.estimators import run_iqae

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
