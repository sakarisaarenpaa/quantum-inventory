"""Removing the annealing bias by extrapolating in annealing time (figure 7).

Figure 5 shows the annealer's leftover error grows with the DC reserve y0,
which flattens the estimated cost curve. Here each candidate on the baseline
y0 slice is annealed at T = 64, 128 and 256, and the T -> infinity value is
estimated by Richardson extrapolation with the decay exponent 1.6 measured in
script 04. Uses the exact statevector, no sampling.
Writes results/07_richardson.csv. Takes a few minutes.
"""

from __future__ import annotations

import time

from _common import write_csv
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import first_stage_cost
from quantum_inventory.quantum.pipeline import (
    balanced_push,
    dqa_sin_statevector_phi,
    local_decay_exponent,
    richardson_extrapolate,
)

T_LADDER = (64, 128, 256)


def main() -> None:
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

    write_csv("07_richardson.csv", rows)

    exact_arg = min(rows, key=lambda r: r["o_exact"])["y0"]
    extr_arg = min(rows, key=lambda r: r["o_extrapolated"])["y0"]
    o_ex = sorted(r["o_extrapolated"] for r in rows)
    print(f"\nexact argmin y0*={exact_arg}, extrapolated argmin y0*={extr_arg}, "
          f"margin {o_ex[1] - o_ex[0]:.3f}")


if __name__ == "__main__":
    main()
