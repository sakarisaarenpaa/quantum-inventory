"""Convergence of the quantum annealer (DQA) on the recourse problem (figure 4).

At the baseline optimizer x* = (3, (1, 1, 1)), measures the residual
temperature delta (expected cost above the true optimum) for the penalty and
the constraint-preserving XY variants: (1) against annealing time T, (2)
against the dispatch charge Kd at T = 64, and (3) per demand scenario at the
largest T. Writes results/04_dqa_convergence.csv. Takes about 20 minutes.
"""

from __future__ import annotations

import time

from _common import write_csv
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import CostParams
from quantum_inventory.quantum.dqa import run_dqa
from quantum_inventory.quantum.state_prep import demand_value_to_bins

Y0, Y = 3, (1, 1, 1)
T_GRID = {"penalty": [4, 8, 16, 32, 64, 128, 256, 512], "xy": [4, 8, 16, 32, 64, 128, 256]}
KD_GRID = [0.0, 0.5, 1.0, 2.0]
KD_T = 64


def with_kd(params: CostParams, kd: float) -> CostParams:
    return CostParams(h0=params.h0, h1=params.h1, Kd=kd, ce=params.ce, p=params.p, h=params.h)


def main() -> None:
    inst = load_instance("baseline")
    rows = []

    # 1) delta(T) per variant
    final_result = {}
    for variant, ts in T_GRID.items():
        for t_layers in ts:
            t0 = time.time()
            res = run_dqa(inst.model, inst.params, Y0, Y, inst.n_recourse,
                          n_layers=t_layers, variant=variant)
            final_result[variant] = res
            rows.append({"experiment": "T_sweep", "variant": variant, "T": t_layers,
                         "Kd": inst.params.Kd, "delta": res.delta,
                         "feasible_prob": res.feasible_prob,
                         "mean_overlap": float(res.scenario_overlap.mean())})
            print(f"T-sweep {variant:8s} T={t_layers:4d}: delta={res.delta:.4f} "
                  f"feas={res.feasible_prob:.4f} ({time.time() - t0:.0f}s)")

    # 2) delta vs Kd at fixed T
    for variant in T_GRID:
        for kd in KD_GRID:
            t0 = time.time()
            res = run_dqa(inst.model, with_kd(inst.params, kd), Y0, Y, inst.n_recourse,
                          n_layers=KD_T, variant=variant)
            rel = res.delta / res.phi_exact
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

    fields = ["experiment", "variant", "T", "Kd", "delta", "feasible_prob",
              "mean_overlap", "scenario", "total_demand_bins", "probability", "overlap"]
    write_csv("04_dqa_convergence.csv", rows + scen_rows, fields)


if __name__ == "__main__":
    main()
