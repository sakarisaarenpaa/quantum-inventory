"""Phase 3 deliverables: DQA residual temperature study (paper Fig. 3 analog).

Three sub-experiments on the baseline instance at x* = (y0=3, y=(1,1,1)):

1. delta(T) for the penalty (a) and constraint-preserving XY (b) variants —
   the annealing-time convergence curve, plus feasible-mass tracking for (a).
2. delta vs dispatch charge Kd at fixed T: at Kd=0 the recourse is
   greedy-trivial; rising Kd probes how much combinatorial hardness the
   anneal absorbs.
3. Per-scenario optimal-recourse overlap |<z*_omega|psi>|^2 at the largest T:
   do rare tail-demand scenarios (which carry the tail costs) converge
   slower?

Writes results/phase3_dqa_convergence.png/.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams
from quantum_inventory.quantum.dqa import run_dqa
from quantum_inventory.quantum.state_prep import demand_value_to_bins

RESULTS = Path(__file__).resolve().parents[1] / "results"
Y0, Y = 3, (1, 1, 1)
T_GRID = {"penalty": [4, 8, 16, 32, 64, 128, 256, 512], "xy": [4, 8, 16, 32, 64, 128, 256]}
KD_GRID = [0.0, 0.5, 1.0, 2.0]
KD_T = 64


def with_kd(params: CostParams, kd: float) -> CostParams:
    return CostParams(h0=params.h0, h1=params.h1, Kd=kd, ce=params.ce, p=params.p, h=params.h)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    inst = load_instance("baseline")
    rows = []

    # 1) delta(T) per variant
    sweep = {}
    final_result = {}
    for variant, ts in T_GRID.items():
        for t_layers in ts:
            t0 = time.time()
            res = run_dqa(inst.model, inst.params, Y0, Y, inst.n_recourse,
                          n_layers=t_layers, variant=variant)
            sweep.setdefault(variant, []).append((t_layers, res.delta, res.feasible_prob))
            final_result[variant] = res
            rows.append({"experiment": "T_sweep", "variant": variant, "T": t_layers,
                         "Kd": inst.params.Kd, "delta": res.delta,
                         "feasible_prob": res.feasible_prob,
                         "mean_overlap": float(res.scenario_overlap.mean())})
            print(f"T-sweep {variant:8s} T={t_layers:4d}: delta={res.delta:.4f} "
                  f"feas={res.feasible_prob:.4f} ({time.time() - t0:.0f}s)")

    # 2) delta vs Kd at fixed T
    kd_curves = {}
    for variant in T_GRID:
        for kd in KD_GRID:
            t0 = time.time()
            res = run_dqa(inst.model, with_kd(inst.params, kd), Y0, Y, inst.n_recourse,
                          n_layers=KD_T, variant=variant)
            rel = res.delta / res.phi_exact
            kd_curves.setdefault(variant, []).append((kd, rel))
            rows.append({"experiment": "Kd_sweep", "variant": variant, "T": KD_T,
                         "Kd": kd, "delta": res.delta,
                         "feasible_prob": res.feasible_prob,
                         "mean_overlap": float(res.scenario_overlap.mean())})
            print(f"Kd-sweep {variant:8s} Kd={kd:.1f}: delta={res.delta:.4f} "
                  f"rel={rel:.3f} ({time.time() - t0:.0f}s)")

    # 3) per-scenario overlap at the largest T (both variants)
    joint = inst.model.joint_pmf()
    scen_rows = []
    for variant, res in final_result.items():
        for v in range(len(res.scenario_overlap)):
            bins = demand_value_to_bins(v, inst.model.n_stores, inst.model.n_levels)
            scen_rows.append({"experiment": "scenario_overlap", "variant": variant,
                              "T": T_GRID[variant][-1], "Kd": inst.params.Kd,
                              "scenario": "-".join(map(str, bins)),
                              "total_demand_bins": sum(bins),
                              "probability": float(joint[bins]),
                              "overlap": float(res.scenario_overlap[v])})

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for variant, pts in sweep.items():
        ts, deltas, _ = zip(*pts, strict=True)
        axes[0].loglog(ts, deltas, "o-", label=f"{variant} variant")
    axes[0].set_xlabel("annealing layers $T$")
    axes[0].set_ylabel(r"residual temperature $\delta$")
    axes[0].set_title(r"$\delta(T)$ at baseline $x^*$ (Fig.-3 analog)")
    axes[0].legend()

    for variant, pts in kd_curves.items():
        kds, rels = zip(*pts, strict=True)
        axes[1].plot(kds, rels, "s-", label=f"{variant} variant")
    axes[1].set_xlabel("dispatch charge $K_d$")
    axes[1].set_ylabel(r"relative error $\delta/\phi$")
    axes[1].set_title(f"Combinatorial hardness vs $K_d$ (T={KD_T})")
    axes[1].legend()

    for variant, marker in (("penalty", "o"), ("xy", "s")):
        pts = [r for r in scen_rows if r["variant"] == variant]
        axes[2].scatter([r["total_demand_bins"] + (0.1 if variant == "xy" else 0) for r in pts],
                        [r["overlap"] for r in pts],
                        s=[2000 * r["probability"] for r in pts],
                        alpha=0.55, marker=marker, label=f"{variant} (T={T_GRID[variant][-1]})")
    axes[2].set_xlabel("total demand (sum of bins); marker size = scenario probability")
    axes[2].set_ylabel(r"$P(z$ optimal $\mid$ scenario$)$")
    axes[2].set_title("Per-scenario convergence")
    axes[2].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase3_dqa_convergence.png", dpi=150)

    with open(RESULTS / "phase3_dqa_convergence.csv", "w", newline="") as fh:
        fields = ["experiment", "variant", "T", "Kd", "delta", "feasible_prob",
                  "mean_overlap", "scenario", "total_demand_bins", "probability", "overlap"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        w.writerows(scen_rows)
    print(f"wrote {RESULTS / 'phase3_dqa_convergence.png'}")


if __name__ == "__main__":
    main()
