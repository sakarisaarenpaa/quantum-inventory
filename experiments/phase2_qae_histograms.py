"""Phase 2 deliverable: canonical QAE vs Monte Carlo histograms (paper Fig. 4).

For the debug-ladder instance, the EXACT sampling distribution of both
estimators of phi(x) at matched sample counts: canonical QAE with m estimate
qubits (outcome pmf read off the QPE statevector) vs 2^(m+1)-shot Monte Carlo
measurement of the same wavefunction's ancilla (Binomial pmf).  The paper
sampled these distributions 10,000 times; statevector simulation gives them
in closed form.

Writes results/phase2_qae_histograms.png and a CSV of the distributions.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quantum_inventory.config import load_instance
from quantum_inventory.quantum.estimators import canonical_qae_pmf, mc_estimator_pmf
from quantum_inventory.quantum.pipeline import build_problem

RESULTS = Path(__file__).resolve().parents[1] / "results"
MS = [5, 6, 7, 8]
RHO, Y0, Y = 0.6, 1, (1, 0)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("debug_small", rho=RHO)
    prob = build_problem(inst.model, inst.params, y0=Y0, y=Y, n_recourse=inst.n_recourse)
    print(
        f"instance=debug_small rho={RHO} x=(y0={Y0}, y={Y})  "
        f"phi={prob.phi_exact:.4f}  a={prob.a_exact:.4f}  n_sys={prob.n_system_qubits}"
    )

    fig, axes = plt.subplots(1, len(MS), figsize=(4 * len(MS), 3.6), sharey=True)
    rows = []
    for ax, m in zip(axes, MS, strict=True):
        t0 = time.time()
        dist = canonical_qae_pmf(prob.a_circuit, prob.grover, m)
        n_mc = 2 ** (m + 1)
        a_mc, p_mc = mc_estimator_pmf(prob.a_exact, n_mc)

        qae = dist.estimate_pmf()
        phi_qae = np.array([prob.a_to_phi(a) for a in qae])
        p_qae = np.array(list(qae.values()))
        phi_mc = prob.a_to_phi(a_mc)

        width = (prob.qu - prob.ql) / n_mc
        ax.bar(phi_mc, p_mc, width=width, alpha=0.6, label=f"MC, {n_mc} shots", color="tab:blue")
        ax.bar(phi_qae, p_qae, width=width, alpha=0.6, label="QAE", color="tab:green")
        ax.axvline(prob.phi_exact, color="tab:red", lw=1.2, label=r"exact $\phi(x)$")
        ax.set_xlim(prob.phi_exact - 0.8, prob.phi_exact + 0.8)
        ax.set_title(f"m={m}  ({2**(m+1) - 1} oracle calls)")
        ax.set_xlabel(r"$\hat\phi(x)$")

        # Concentration within one QAE grid step of the truth — the paper's
        # framing ("higher chance of estimating the true value").  RMSE is a
        # poor summary for canonical QAE: the QPE outcome pmf has ~1/j^2
        # tails, so RMSE is dominated by rare far outliers (hence the 8/pi^2
        # confidence statement in the paper rather than a variance bound).
        delta = np.pi / 2**m * (prob.qu - prob.ql)  # max |d phi| per grid step
        conc_qae = float(p_qae[np.abs(phi_qae - prob.phi_exact) <= delta].sum())
        conc_mc = float(p_mc[np.abs(phi_mc - prob.phi_exact) <= delta].sum())
        print(
            f"m={m}: P(|err|<=grid step {delta:.3f}) QAE={conc_qae:.3f} "
            f"MC={conc_mc:.3f}  ({time.time() - t0:.0f}s)"
        )
        rows.append(
            {"m": m, "delta_phi": delta, "concentration_qae": conc_qae, "concentration_mc": conc_mc}
        )
    axes[0].set_ylabel("probability mass")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Canonical QAE vs Monte Carlo sampling of the same wavefunction "
        f"(debug ladder, exact distributions; $\\phi$={prob.phi_exact:.3f})"
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "phase2_qae_histograms.png", dpi=150)

    with open(RESULTS / "phase2_qae_histograms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {RESULTS / 'phase2_qae_histograms.png'}")


if __name__ == "__main__":
    main()
