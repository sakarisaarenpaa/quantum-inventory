"""Phase 5, experiment 3 — resource extrapolation to retail-scale networks.

Extrapolates qubits and CX counts for one quantum evaluation of phi_hat(x)
to N = 50..1000 stores using the model in ``quantum.resources`` (measured
gate constants + Phase-3 annealing anchor + Phase-4 oracle calibration).
Reference point for context: ~7.5k logical qubits / T-depth 4.6e7 estimated
for the analogous derivative-pricing QAE application (paper ref [51]).
Phase 7 adds the noise-side bound: the max useful Grover power before error
correction is ~1/(2 * DEPOL_ALPHA * p2 * cx_per_A), so at p2 = 1e-3 these
depths cap QAE at k_max = 0 — the Monte Carlo rate — putting every row of
this table firmly in fault-tolerant territory (see resources.py,
noise_limited_grover_power).

Writes results/exp3_resources.csv and prints the table.
"""

from __future__ import annotations

import csv
from pathlib import Path

from quantum_inventory.quantum.resources import ResourceParams, estimate

RESULTS = Path(__file__).resolve().parents[1] / "results"
NS = [3, 10, 50, 100, 500, 1000]


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    print(f"{'N':>5} {'qubits':>7} {'n_y':>6} {'T_poly':>10} {'M':>6} "
          f"{'CX/eval poly(full)':>18} {'poly(ring)':>12} {'worst-case':>12}")
    for n in NS:
        full = estimate(n, mixer="full")
        ring = estimate(n, mixer="ring")
        rows.append({
            "n_stores": n, "qubits": full.qubits, "n_y": full.n_y, "y0": full.y0,
            "cx_state_prep": full.cx_state_prep, "cx_per_layer_full": full.cx_per_layer,
            "cx_per_layer_ring": ring.cx_per_layer, "layers_poly": full.layers_poly,
            "layers_worst": full.layers_worst, "grover_apps": full.grover_apps,
            "cx_total_poly_full": full.cx_total_poly,
            "cx_total_poly_ring": ring.cx_total_poly,
            "cx_total_worst_full": full.cx_total_worst,
        })
        print(f"{n:>5} {full.qubits:>7} {full.n_y:>6} {full.layers_poly:>10.2e} "
              f"{full.grover_apps:>6.0f} {full.cx_total_poly:>18.2e} "
              f"{ring.cx_total_poly:>12.2e} {full.cx_total_worst:>12.2e}")

    p = ResourceParams()
    signal = p.angle_budget * p.phi_per_store / p.q_store_max
    print(f"\nGrover applications M = {estimate(3).grover_apps:.0f} for 1% relative phi"
          f" precision — independent of N and |Omega| (F_sin signal constant "
          f"c*phi/N = {signal:.4f}).")
    print("Reference: ~7.5e3 logical qubits, T-depth 4.6e7 for the derivative-"
          "pricing QAE analogue (paper ref [51]).")
    print("Phase-4 caveat: T must be budgeted for the largest candidate's "
          "recourse register (delta is x-dependent).")

    with open(RESULTS / "exp3_resources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {RESULTS / 'exp3_resources.csv'}")


if __name__ == "__main__":
    main()
