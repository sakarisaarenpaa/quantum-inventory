"""Phase 4b (v2): remove the x-dependent annealing bias by T-extrapolation.

Phase 4 showed the residual temperature delta grows with the DC reserve y0,
flattening the estimated objective surface and nearly erasing the argmin
margin.  Here each candidate on the baseline y0-slice is annealed at
T = 64, 128, 256 and the T -> infinity value is obtained by fixed-exponent
Richardson extrapolation on the (128, 256) pair, using the decay exponent
p = 1.6 measured independently in Phase 3.  The correction costs a constant
factor (~3x one evaluation) and turns the systematic annealing bias into a
correctable quantity; the small T-independent F_sin oracle bias remains.

Statevector estimator (no sampling) — the correction targets the systematic
error; under sampling the same formula applies to IQAE outputs with the
noise scaled by the extrapolation weights (~2.3x at p=1.6).

Writes results/phase4b_richardson.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import first_stage_cost
from quantum_inventory.quantum.pipeline import (
    balanced_push,
    dqa_sin_statevector_phi,
    local_decay_exponent,
    richardson_extrapolate,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
T_LADDER = (64, 128, 256)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("baseline")
    rows = []
    for y0 in range(0, 5):
        y = balanced_push(inst.total_stock - y0, 3, 3)
        phis, deltas = {}, {}
        for t in T_LADDER:
            t0 = time.time()
            phi_hat, delta, phi_exact = dqa_sin_statevector_phi(
                inst.model, inst.params, y0, y, inst.n_recourse, t
            )
            phis[t], deltas[t] = phi_hat, delta
            print(f"y0={y0} T={t}: phi_hat={phi_hat:.4f} delta={delta:.4f} "
                  f"({time.time() - t0:.0f}s)")
        phi_inf = richardson_extrapolate(phis[T_LADDER[-2]], phis[T_LADDER[-1]])
        p_local = local_decay_exponent(*(phis[t] for t in T_LADDER))
        f = first_stage_cost(y0, y, inst.params)
        rows.append({
            "y0": y0, "y": "-".join(map(str, y)),
            "phi_exact": phi_exact, "o_exact": f + phi_exact,
            **{f"phi_T{t}": phis[t] for t in T_LADDER},
            **{f"delta_T{t}": deltas[t] for t in T_LADDER},
            "phi_extrapolated": phi_inf, "o_extrapolated": f + phi_inf,
            "local_p": p_local,
        })
        print(f"y0={y0}: phi_inf={phi_inf:.4f} (exact {phi_exact:.4f}, "
              f"err {phi_inf - phi_exact:+.4f}; raw T=256 err "
              f"{phis[256] - phi_exact:+.4f}; local p={p_local:.2f})")

    with open(RESULTS / "phase4b_richardson.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    exact_arg = min(rows, key=lambda r: r["o_exact"])["y0"]
    extr_arg = min(rows, key=lambda r: r["o_extrapolated"])["y0"]
    o_ex = sorted(r["o_extrapolated"] for r in rows)
    print(f"\nexact argmin y0*={exact_arg}, extrapolated argmin y0*={extr_arg}, "
          f"margin {o_ex[1] - o_ex[0]:.3f}")
    print(f"wrote {RESULTS / 'phase4b_richardson.csv'}")


if __name__ == "__main__":
    main()
