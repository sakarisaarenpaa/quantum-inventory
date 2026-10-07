"""Canonical QAE vs Monte Carlo estimate distributions (figure 3).

On the small debug instance, computes the exact distribution of the phi
estimate for canonical QAE with m = 5..8 estimation qubits and for Monte
Carlo with the same number of oracle calls. Both are exact (statevector and
binomial pmfs), no sampling. Writes results/03_qae_histograms.csv with one
row per (m, estimator, estimate value). Runs in under a minute.
"""

from __future__ import annotations

import time

import numpy as np

from _common import write_csv
from quantum_inventory.config import load_instance
from quantum_inventory.quantum.estimators import canonical_qae_pmf, mc_estimator_pmf
from quantum_inventory.quantum.pipeline import build_problem

MS = [5, 6, 7, 8]
RHO, Y0, Y = 0.6, 1, (1, 0)


def main() -> None:
    inst = load_instance("debug_small", rho=RHO)
    prob = build_problem(inst.model, inst.params, y0=Y0, y=Y, n_recourse=inst.n_recourse)
    print(
        f"instance=debug_small rho={RHO} x=(y0={Y0}, y={Y})  "
        f"phi={prob.phi_exact:.4f}  a={prob.a_exact:.4f}  n_sys={prob.n_system_qubits}"
    )

    rows = []
    for m in MS:
        t0 = time.time()
        n_mc = 2 ** (m + 1)
        qae = canonical_qae_pmf(prob.a_circuit, prob.grover, m).estimate_pmf()
        phi_qae = np.array([prob.a_to_phi(a) for a in qae])
        p_qae = np.array(list(qae.values()))
        a_mc, p_mc = mc_estimator_pmf(prob.a_exact, n_mc)
        phi_mc = prob.a_to_phi(a_mc)

        common = {"m": m, "oracle_calls": n_mc - 1, "phi_exact": prob.phi_exact,
                  "bar_width": (prob.qu - prob.ql) / n_mc}
        rows += [{**common, "estimator": "qae", "phi": f, "prob": p}
                 for f, p in zip(phi_qae, p_qae, strict=True)]
        rows += [{**common, "estimator": "mc", "phi": f, "prob": p}
                 for f, p in zip(phi_mc, p_mc, strict=True) if p > 1e-12]

        # Mass within one QAE grid step of the truth: the paper's framing.  RMSE
        # is a poor summary for canonical QAE, whose outcome pmf has ~1/j^2 tails.
        delta = np.pi / 2**m * (prob.qu - prob.ql)
        conc_qae = float(p_qae[np.abs(phi_qae - prob.phi_exact) <= delta].sum())
        conc_mc = float(p_mc[np.abs(phi_mc - prob.phi_exact) <= delta].sum())
        print(
            f"m={m}: P(|err|<=grid step {delta:.3f}) QAE={conc_qae:.3f} "
            f"MC={conc_mc:.3f}  ({time.time() - t0:.0f}s)"
        )
    write_csv("03_qae_histograms.csv", rows)


if __name__ == "__main__":
    main()
