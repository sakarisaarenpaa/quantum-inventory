"""How much two-qubit gate noise the tail-risk advantage survives (figure 10).

(A) Density-matrix simulation of the small debug tail circuit under CX
depolarizing noise at rate p2, fitting the damped Grover law
p(k) = b + (sin^2((2k+1) theta) - b) exp(-lam (2k+1)) with lam linear in p2.
(B) Noisy statevector trajectories on the 15-qubit baseline circuit confirm
the law at scale and fix alpha = lam / (p2 * CX per application of A).
(C) The calibrated law drives depth-capped MLAE error curves over a grid of
p2 and query budgets, giving the threshold p2* below which noisy QAE still
beats RQMC (from script 09) at M = 32,768.
(D) Full noisy-simulator MLAE runs at one p2 check the model's predictions.
Writes results/10_noise.csv. Parts B and D take about 2 hours, so run it
detached (nohup); A and C alone finish in minutes.
"""

from __future__ import annotations

import time

import numpy as np

from _common import RESULTS, read_csv, write_csv
from quantum_inventory.classical.exact import select_tail_threshold, solve
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables

SEED0 = 707
TARGET_P = 0.02

# Part A: debug_small (6 qubits, Q = 156 cx) — rates where lam*(2k+1) is O(1)
A_P2_GRID = [5e-5, 1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3]
A_KS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]

# Part B: baseline (15 qubits) — k-grids sized so lam*(2k+1) spans ~0.1-2.5
# at the expected alpha ~ 0.85 (Part A), plus the k=0 anchor
B_GRIDS = {3e-6: [0, 2, 4, 8, 16, 24], 1e-5: [0, 1, 2, 4, 8, 12], 3e-5: [0, 1, 2, 3, 4, 6]}
N_TRAJ = 100

# Part C: analytic sweep — query budgets through the budget_schedule policy
# (noise cap k_max(lam) + the >=100-shots-per-round mode-hopping guard)
C_P2_GRID = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
M_GRID = [2**j for j in range(9, 18)]            # 512 .. 131072 queries
N_REPS = 200
FRONTIER_M = 32_768

# Part D
D_P2 = 1e-5
D_SEEDS = 6

# RQMC anchors from script 09, used if results/09_tail_risk.csv is absent
RQMC_FALLBACK = {3: 1.61e-4, 10: 4.93e-4}


def baseline_tail_problem():
    from quantum_inventory.quantum.pipeline import build_tail_problem

    inst = load_instance("baseline")
    x = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3).best
    tables = all_store_tables(x.y, inst.params, inst.model.tail, 4, inst.n_recourse)
    thresh, p = select_tail_threshold(inst.model, tables, x.y0, TARGET_P)
    prob = build_tail_problem(inst.model, inst.params, x.y0, x.y, inst.n_recourse, thresh)
    assert abs(prob.a_exact - p) < 1e-12
    print(f"baseline tail at x*=(y0={x.y0}, y={x.y}): t={thresh:.3f}  a={p:.10f}")
    return prob


def small_tail_problem():
    from quantum_inventory.classical.exact import scenario_recourse
    from quantum_inventory.quantum.pipeline import build_tail_problem

    inst = load_instance("debug_small", rho=0.6)
    tables = all_store_tables((1, 0), inst.params, inst.model.tail, 2, inst.n_recourse)
    y0 = 1
    bins, _ = inst.model.scenarios()
    q, _ = scenario_recourse(tables, y0, bins)
    thresh = float(np.median(np.unique(q)))
    return build_tail_problem(inst.model, inst.params, y0, (1, 0), inst.n_recourse, thresh)


def cx_per_a_unit(prob) -> float:
    """Measured cx per unit of damping (one application of A ~ CX(Q)/2)."""
    from quantum_inventory.quantum.noise import basis_pair

    _, q_basis = basis_pair(prob)
    return q_basis.count_ops().get("cx", 0) / 2.0


def rqmc_anchor(n_stores: int) -> float:
    """RQMC RMSE at FRONTIER_M calls measured by script 09, with fallback."""
    if (RESULTS / "09_tail_risk.csv").exists():
        for row in read_csv("09_tail_risk.csv"):
            if (
                row["series"] == "rqmc"
                and int(row["n_stores"]) == n_stores
                and int(row["oracle_calls"]) == FRONTIER_M
            ):
                return float(row["rmse_p"])
    return RQMC_FALLBACK[n_stores]


def calibrate(prob, p2_ks: dict[float, list[int]], shots: int, method: str,
              instance: str, seed_base: int, rows: list[dict]) -> dict[float, object]:
    """Measure Grover levels and fit the damping law per p2; log wall time."""
    from quantum_inventory.quantum.noise import fit_damping, measure_grover_levels

    unit = cx_per_a_unit(prob)
    fits = {}
    for i, (p2, ks) in enumerate(sorted(p2_ks.items())):
        pts = []
        for k in ks:
            t0 = time.perf_counter()
            (pt,) = measure_grover_levels(
                prob, [k], p2, shots=shots, seed=seed_base + 1000 * i + k, method=method
            )
            pts.append(pt)
            print(f"  {instance} p2={p2:g} k={k}: p1={pt.p1:.4f}±{pt.stderr:.4f}  "
                  f"[{time.perf_counter() - t0:.1f}s]", flush=True)
            rows.append(dict(part="damping", instance=instance, p2=p2, k=k,
                             shots=pt.shots, p1=pt.p1, stderr=pt.stderr))
        fit = fit_damping(pts, prob.a_exact)
        alpha = fit.lam / (p2 * unit)
        fits[p2] = fit
        print(f"  {instance} p2={p2:g}: lam={fit.lam:.5f}±{fit.lam_stderr:.5f} "
              f"floor={fit.floor:.3f} maxres={fit.max_abs_residual:.1e} alpha={alpha:.3f}")
        rows.append(dict(part="lambda", instance=instance, p2=p2, lam=fit.lam,
                         lam_stderr=fit.lam_stderr, floor=fit.floor, alpha=alpha))
    return fits


def rmse_at_budget(a_true, lam, floor, m_budget, seed):
    """(k_max, queries, rmse) at ~m_budget queries via the depth policy."""
    from quantum_inventory.quantum.mlae import budget_schedule, synthetic_mlae_errors

    k_max, shots = budget_schedule(m_budget, lam)
    queries, errs = synthetic_mlae_errors(
        a_true, lam, k_max, shots, N_REPS, seed=seed, floor=floor
    )
    return k_max, shots, queries, float(np.sqrt(np.mean(errs**2)))


def rmse_curve(a_true, lam, floor, seed_base, rows, p2, instance="baseline"):
    curve = []
    for j, m_budget in enumerate(M_GRID):
        k_max, shots, queries, rmse = rmse_at_budget(
            a_true, lam, floor, m_budget, seed_base + j
        )
        curve.append((queries, rmse))
        rows.append(dict(part="rmse", instance=instance, p2=p2, k_max=k_max,
                         shots=shots, queries=queries, rmse_a=rmse,
                         n_reps=N_REPS, lam=lam, floor=floor))
    return curve


def main() -> None:
    rows: list[dict] = []
    t_start = time.perf_counter()

    # ---- Part A: exact damping law at debug_small scale
    print("Part A: exact lambda law (debug_small, density matrix)")
    small = small_tail_problem()
    unit_small = cx_per_a_unit(small)
    print(f"  debug_small: a={small.a_exact:.4f}  cx/A-unit={unit_small:.0f}")
    fits_a = calibrate(small, {p2: A_KS for p2 in A_P2_GRID}, shots=0,
                       method="density_matrix", instance="debug_small",
                       seed_base=SEED0, rows=rows)
    lams = np.array([fits_a[p2].lam for p2 in A_P2_GRID])
    p2s = np.array(A_P2_GRID)
    alpha_small = float(np.sum(lams * p2s) / np.sum(p2s**2) / unit_small)
    print(f"  alpha_small = {alpha_small:.4f}  "
          f"(per-p2 spread {lams / (p2s * unit_small)})")

    # ---- Part B: trajectory validation at baseline scale
    print("Part B: baseline trajectory validation (15 qubits, statevector)")
    prob = baseline_tail_problem()
    unit = cx_per_a_unit(prob)
    print(f"  baseline: cx/A-unit={unit:.0f}")
    fits_b = calibrate(prob, B_GRIDS, shots=N_TRAJ, method="statevector",
                       instance="baseline", seed_base=SEED0 + 10_000, rows=rows)
    alphas_b = np.array([fits_b[p2].lam / (p2 * unit) for p2 in sorted(B_GRIDS)])
    alpha = float(np.mean(alphas_b))
    floor_b = float(np.mean([fits_b[p2].floor for p2 in sorted(B_GRIDS)]))
    print(f"  alpha_baseline = {alpha:.4f} (per-p2 {alphas_b}), "
          f"floor = {floor_b:.3f}  vs alpha_small = {alpha_small:.4f}")

    # ---- Part C: analytic sweep and the frontier
    print("Part C: analytic depth-capped MLAE sweep")
    a_true = prob.a_exact
    rmse_curve(a_true, 0.0, 0.5, SEED0 + 50_000, rows, p2=0.0, instance="noiseless")
    frontier = []
    for i, p2 in enumerate(C_P2_GRID):
        lam = alpha * p2 * unit
        rmse_curve(a_true, lam, floor_b, SEED0 + 51_000 + 100 * i, rows, p2=p2)
        k_max, _, queries, rmse = rmse_at_budget(
            a_true, lam, floor_b, FRONTIER_M, SEED0 + 52_000 + i
        )
        frontier.append((p2, rmse))
        rows.append(dict(part="frontier", instance="baseline", p2=p2, k_max=k_max,
                         queries=queries, rmse_a=rmse, lam=lam, n_reps=N_REPS))
        print(f"  p2={p2:g}: lam={lam:.4f} k_max={k_max} "
              f"rmse@{FRONTIER_M}={rmse:.2e}")

    anchor3 = rqmc_anchor(3)
    p2_star = None
    for (p2_lo, r_lo), (p2_hi, r_hi) in zip(frontier, frontier[1:], strict=False):
        if r_lo <= anchor3 <= r_hi:      # first bracketing pair, scanning up in p2
            t = (np.log(anchor3) - np.log(r_lo)) / (np.log(r_hi) - np.log(r_lo))
            p2_star = float(np.exp(np.log(p2_lo) + t * (np.log(p2_hi) - np.log(p2_lo))))
            break
    if p2_star is None:      # no crossing on the grid — report the relevant bound
        p2_star = C_P2_GRID[-1] if frontier[-1][1] < anchor3 else C_P2_GRID[0]
        print(f"  WARNING: RQMC anchor not bracketed by the p2 grid; "
              f"p2* clipped to {p2_star:g}")
    rows.append(dict(part="frontier", instance="p2_star", p2=p2_star, rmse_a=anchor3,
                     queries=FRONTIER_M))
    print(f"  headline: p2* = {p2_star:.2e}  "
          f"(noisy MLAE matches RQMC rmse {anchor3:.2e} at M={FRONTIER_M})")
    # N=10 commentary: the RQMC target loosens ~3x but no scalable tail
    # oracle exists at N=10 (the exact threshold oracle is scenario-
    # exponential), so p2* would shift by anchor ratio / circuit-size ratio
    anchor10 = rqmc_anchor(10)
    rows.append(dict(part="frontier", instance="n10-anchor", p2=0.0, rmse_a=anchor10,
                     queries=FRONTIER_M))
    print(f"  N=10 note: RQMC anchor {anchor10:.2e} is {anchor10 / anchor3:.1f}x looser; "
          "p2* scales by that factor divided by the (oracle-dependent) growth in cx/A")

    # ---- Part D: simulator endorsement at estimator level
    print(f"Part D: noisy-simulator MLAE endorsement at p2={D_P2:g}")
    from quantum_inventory.quantum.mlae import (
        max_grover_power,
        run_mlae,
        synthetic_mlae_errors,
    )
    from quantum_inventory.quantum.noise import fit_damping, measure_grover_levels

    # The likelihood needs the law accurate over the depths the estimator
    # samples, not over the whole sweep: refit locally at k <= k_max (see
    # fit_damping's k_max note — the global fit biases a_hat low by ~6e-3).
    lam_d = alpha * D_P2 * unit
    k_max_d = max_grover_power(lam_d)
    local = fit_damping(
        measure_grover_levels(prob, [k for k in B_GRIDS[D_P2] if k <= 2 * k_max_d],
                              D_P2, shots=N_TRAJ, seed=SEED0 + 10_000 + 1000,
                              method="statevector"),
        prob.a_exact,
        k_max=2 * k_max_d,
    )
    lam_d, floor_d = local.lam, local.floor
    print(f"  local calibration at k<={2 * k_max_d}: lam={lam_d:.4f} "
          f"floor={floor_d:.3f} maxres={local.max_abs_residual:.3f} "
          f"(global floor was {fits_b[D_P2].floor:.3f})")
    errs = []
    for s in range(D_SEEDS):
        t0 = time.perf_counter()
        out = run_mlae(prob, k_max=k_max_d, shots=100, p2=D_P2, lam=lam_d,
                       floor=floor_d, seed=SEED0 + 70_000 + s)
        errs.append(out.a_hat - a_true)
        print(f"  seed {s}: a_hat={out.a_hat:.6f} err={errs[-1]:+.2e} "
              f"queries={out.oracle_queries}  [{time.perf_counter() - t0:.0f}s]",
              flush=True)
    rmse_sim = float(np.sqrt(np.mean(np.array(errs) ** 2)))
    queries_d, model_errs = synthetic_mlae_errors(
        a_true, lam_d, k_max_d, 100, 1000, seed=SEED0 + 80_000, floor=floor_d
    )
    rmse_model = float(np.sqrt(np.mean(model_errs**2)))
    rows.append(dict(part="endorse", instance="baseline", p2=D_P2, k_max=k_max_d,
                     shots=100, queries=queries_d, rmse_a=rmse_sim, n_reps=D_SEEDS,
                     lam=lam_d, floor=floor_d))
    rows.append(dict(part="endorse", instance="model", p2=D_P2, k_max=k_max_d,
                     shots=100, queries=queries_d, rmse_a=rmse_model, n_reps=1000,
                     lam=lam_d, floor=floor_d))
    print(f"  simulator rmse={rmse_sim:.2e} ({D_SEEDS} seeds) vs "
          f"model rmse={rmse_model:.2e} — ratio {rmse_sim / rmse_model:.2f}")

    # ---- CSV
    cols = ["part", "instance", "p2", "k", "k_max", "shots", "queries", "p1",
            "stderr", "lam", "lam_stderr", "floor", "alpha", "rmse_a", "n_reps"]
    write_csv("10_noise.csv", rows, cols)
    print(f"total {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
