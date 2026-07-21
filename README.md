# quantum-inventory

Two-stage **quantum stochastic optimization** for a multi-echelon inventory
problem: the DQA + QAE algorithm of Rotello et al.,
[*Calculating the expected value function of a two-stage stochastic
optimization program with a quantum algorithm*](https://arxiv.org/abs/2402.15029),
adapted from stochastic unit commitment to DC/store replenishment under
**correlated store demand**. Everything is validated against exact classical
enumeration; all quantum circuits are simulated classically with Qiskit Aer.

## Problem

Single distribution center (reserve `y0`), N stores (push `y_i`), one
slow-moving SKU, one period, total stock `S`. Demand per store lives on bins
`{0,1,2,"3+"}` (the top bin is censored; its cost uses `E[cost | demand >= 3]`
under a tail distribution). Demand is correlated through a K-state latent
market factor (quiet/normal/busy/promo) with a knob `rho` sweeping
independence → strong tail dependence at fixed marginals. After demand `xi` is
revealed, recourse ships `z_i` units from the reserve (`sum z_i <= y0`) with a
fixed dispatch charge `Kd`, per-unit expediting `ce`, shortage penalty `p` and
markdown cost `h`:

```
Q(x, xi) = min_z  sum_i [ Kd*1[z_i>0] + ce*z_i + p*(xi_i - y_i - z_i)^+ + h*(y_i + z_i - xi_i)^+ ]
           s.t.   sum_i z_i <= y0
```

The fixed dispatch charge makes the recourse combinatorial, and demand
correlation breaks the independence assumptions behind analytical
(newsvendor / Clark–Scarf) methods — this is the setting where classical
scenario-based methods suffer most.

The quantum kernel estimates the expected value function
`phi(x) = E[Q(x, xi)]` for a candidate allocation `x`; a classical outer loop
minimizes `f(x) + phi(x)` over the feasible integer allocations of `S`.

## Method

- **Correlated demand state prep `V_xi`** (`quantum/state_prep.py`): a latent
  loader plus N·K conditional loaders — **linear in the number of stores**,
  never exponential in the joint scenario space. Statevector amplitudes match
  the analytic joint pmf to 1e-12.
- **Cost Hamiltonian `H_Q`** (`quantum/hamiltonian.py`): per-store diagonal
  operators (with an exact Walsh–Hadamard Z-decomposition for gate
  accounting); censored-tail correction lives in a single shared module
  (`cost_tables.py`) used by both classical and quantum paths.
- **Digitized quantum annealing** (`quantum/dqa.py`) solves the recourse: a
  penalty variant (binary `z`, transverse-field mixer) and a
  constraint-preserving variant (popcount-unary `z` + slack, Dicke initial
  state, pair-normalized XY mixer that conserves feasibility exactly).
- **Cost oracle + amplitude estimation** (`quantum/oracle.py`,
  `estimators.py`): a validation-only exact oracle, plus a scalable linearized
  `F_sin` oracle (per-store controlled rotations, small-angle bias corrected
  classically); canonical QPE-QAE with exact outcome distributions, and IQAE
  via qiskit-algorithms + Aer.
- **Classical baselines** (`classical/exact.py`, `classical/monte_carlo.py`,
  `classical/variance_reduction.py`): exact enumeration ground truth, a Monte
  Carlo estimator with exact per-sample recourse, and variance-reduced
  opponents (antithetic variates, control variates, randomized quasi-Monte
  Carlo) for an honest strongest-classical comparison.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[quantum,dev]"
pytest
```

Requires Python ≥ 3.11. The classical components need only numpy/scipy/pyyaml;
`[quantum]` pulls qiskit + qiskit-aer + qiskit-algorithms.

## Quickstart

```python
from quantum_inventory.config import load_instance
from quantum_inventory.classical.exact import solve

inst = load_instance("baseline", rho=0.5)
sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
print(sol.best)   # exact optimizer x* = (y0, y) with objective breakdown
```

## Reproducing the results

Each script writes its data and figures to `results/` (gitignored — everything
regenerates from code); `experiments/make_figures.py` builds the publication
figures in `figures/`:

```bash
python experiments/phase0_exact_surface.py    # exact o(x) surface + y0* vs rho
python experiments/phase1_mc_error.py         # MC RMSE vs samples, ~M^-0.5
python experiments/phase2_qae_histograms.py   # canonical QAE vs MC histograms
python experiments/phase2_money_plot.py       # IQAE 1/M vs MC 1/sqrt(M), ~25 min
python experiments/phase3_dqa_convergence.py  # DQA delta(T), Kd hardness, ~20 min
python experiments/phase4_end_to_end.py       # end-to-end pipeline + argmin grid, ~30 min
python experiments/phase4b_richardson.py      # Richardson bias removal
python experiments/phase5_variance_reduction.py  # variance-reduced classical baselines vs QAE
python experiments/phase6_tail_risk.py        # tail-probability estimand: P(Q >= t), ~40 min
python experiments/phase7_noise.py            # noise-limited QAE: fidelity frontier, ~3 h
python experiments/exp1_correlation_sweep.py  # pooling vs correlation (headline econ)
python experiments/exp2_stateprep_cost.py     # V_xi gate accounting vs N, K
python experiments/exp3_resource_extrapolation.py  # table to N=1000 stores
```

Simulation gotcha worth knowing: when idle qubits are present, qiskit's
transpiler synthesizes a bare multi-controlled X with a relative-phase
dirty-ancilla method. Forward probabilities look perfect, but the phases
corrupt Grover interference (QAE silently converges to the wrong amplitude).
The recourse writer therefore builds its MCX as X-wrap + H·MCPhase(π)·H,
which is phase-exact; `test_writer_transpiles_phase_exactly` and
`test_grover_rotation_law_at_baseline_scale` guard the regression.

## Layout

```
config/instances.yaml         # costs, stock, mixture params, correlation knob
src/quantum_inventory/
  cost_tables.py              # per-store cost tables + censored-tail correction
  demand_model.py             # latent-mixture demand: joint pmf, sampler, rho knob
  config.py                   # YAML -> typed Instance
  classical/exact.py          # exact phi(x), o(x), q-bounds, optimizer
  classical/monte_carlo.py    # MC baseline with exact recourse
  classical/variance_reduction.py  # antithetic, control-variate, RQMC estimators
  quantum/                    # state prep, H_Q, DQA, oracles, QAE, noise, MLAE, resources
tests/                        # anchors + brute-force cross-checks
experiments/                  # runnable experiments; deliverable figures
```

## Strengthened classical baselines

Plain MC is the *weakest* fair classical opponent, so Phase 5
(`classical/variance_reduction.py`, `figures/fig8_variance_reduction`) fields
variance-reduced estimators against QAE on the same instance at x*, with the
same oracle-call accounting (one demand sample = one application of A):

- **Antithetic variates** buy essentially nothing here (measured ~1.1× RMSE):
  the recourse cost is convex and dominated by the rare promo state, so the
  antithetic pair correlation is only about −0.10.
- **Control variates** (the separable no-recourse cost, whose expectation is
  exact from per-store marginals) cut RMSE ~2.5× but keep the M^(−1/2) rate.
- **Randomized QMC** (scrambled Sobol over the (1+N)-dimensional uniform cube)
  improves the *rate* itself: measured slope −0.81, statistically identical to
  IQAE's measured −0.82, and combined with the control variate it reaches
  lower absolute error than IQAE at equal oracle calls (0.007 vs 0.012 at
  ~2–3k calls).

The honest conclusion: on this low-dimensional integrand (1 latent + N = 3
store coordinates), the QAE rate advantage over the *strongest* classical
estimator disappears — QMC already delivers near-O(1/M) classically.  The
rate-separation claim below is therefore against i.i.d. MC specifically; the
regime where QAE's O(1/M) has no classical counterpart is high effective
dimension (many stores / rough integrands), where QMC degrades toward
O(1/√M) but the quantum kernel's scenario-count independence keeps its rate.

### Where the quantum rate survives: tail risk

RQMC's win above is not about low *nominal* dimension: E[Q] is a sum of
per-store costs, so its variance lives in first-order ANOVA terms and RQMC
keeps slope ≈ −0.8 with >10× gains even at N = 8–12 stores with rho = 0 and a
tight reserve.  What breaks it is changing the **estimand** to the tail
probability P(Q ≥ t) (p ≈ 2%) — the number a risk manager needs for chance
constraints and VaR.  The indicator concentrates all variance on a thin
diagonal boundary (a pure high-order interaction): RQMC's gain collapses to
1.2–1.6× with measured slope −0.55 at N = 10, and control variates /
antithetic pairs die on indicators too.  Meanwhile the amplitude *is* that
probability (`quantum/oracle.py:f_threshold_gate`, an indicator-angle
F_exact; the Woerner–Egger quantum-risk-analysis setting), so the QAE chain
runs unchanged — measured on the N = 3 tail at slope −0.87 with RMSE
9×10⁻⁵ at ~7k oracle calls, where MC sits at 1.4×10⁻³ and RQMC at
4×10⁻⁴ — and its query count for a target precision depends on the
amplitude, not on N.  Phase 6 (`experiments/phase6_tail_risk.py`,
fig9) is this comparison; the DP recourse solver
(`classical/exact.py:recourse_cost_dp`) is what makes the N = 10 classical
side computable at all (the z-grid enumeration is exponential in N).

### What that advantage costs in gate fidelity

Phase 7 (`experiments/phase7_noise.py`, fig10) prices the tail-risk
advantage in hardware terms.  Two-qubit depolarizing noise at rate p₂ damps
the Grover oscillation as p(k) = b + (sin²((2k+1)θ) − b)·e^(−λ(2k+1)) with
λ = α·p₂·CX_A — fitted **exactly** (density matrix, α = 0.84 across six
noise rates at debug_small scale) and endorsed by noise trajectories on the
15-qubit baseline chain (α ≈ 0.7 ± 0.3; the transpiled chain costs CX_A ≈
19,385 per application of A).  Damping caps the useful Grover power at
k_max ≈ 1/(2λ), which bends the QAE rate from 1/M back to 1/√M; a
depth-capped MLAE (`quantum/mlae.py`, with the damping calibrated into its
likelihood) rides that cap.  The measured frontier: noisy QAE still beats
the Phase-6 RQMC anchor at M = 32,768 only below **p₂\* ≈ 2.4×10⁻⁷** —
roughly 4,000× beyond today's ~10⁻³ hardware, which turns the "fault-
tolerant territory" caveat below into a number.

Two implementation notes that cost real debugging time, both guarded by
tests in `tests/test_noise.py`:

- **Aer's measured counts are not seed-faithful for noisy circuits at ≥14
  qubits** — gate fusion collapses the sampling, so independent seeds
  return byte-identical counts.  Calibration and estimator therefore both
  sample from per-trajectory saved probabilities
  (`noise.py:trajectory_probabilities`).
- **The damping law is an *effective* model, so it must be calibrated over
  the depths the estimator actually samples.**  A fit spanning the full
  k-sweep buys accuracy at high k — where the oscillation is dead and
  carries no information — at the cost of the low-k range a depth-capped
  MLAE uses: at p₂ = 1e-5 the global fit overpredicts the ancilla
  probability by +0.02…+0.08 for k ≤ 4, biasing the estimate low by ~6×10⁻³
  at an amplitude of 0.013.  `fit_damping(..., k_max=...)` restricts the
  fit and cuts the worst residual there from 0.076 to 0.011.  This bounds
  what the calibrated model is *for*: it predicts k_max and the convergence
  rate (which is what the frontier above rests on) far more accurately than
  it predicts a point estimate at small amplitude.

## Scope and limitations

What this repo demonstrates:

1. **Correctness** — the quantum estimate converges to the exact expected
   value function computed by enumeration.
2. **Convergence-rate separation** — O(1/M) for QAE vs O(1/√M) for i.i.d.
   Monte Carlo on the same wavefunction (see *Strengthened classical
   baselines* for how far randomized QMC closes this gap classically).
3. **Scenario-count independence** — the quantum kernel's cost depends on the
   recourse register size and target precision, not on the number of demand
   scenarios (4^N for N stores).
4. **A resource estimate for the retail domain** — qubits and gate counts as
   a function of stores, demand levels and allocation granularity.

What it does **not** claim:

- Any wall-clock speedup — simulation is classical and exponentially costly.
- Advantage over classical exact enumeration at demo scale (a spreadsheet
  beats everything at N=3; the claims are about scaling structure).
- NISQ practicality — canonical QAE is deep, and the resource estimates above
  are firmly in fault-tolerant territory; Phase 7 quantifies this as a
  2-qubit error-rate threshold p₂* ≈ 2.4×10⁻⁷ for the tail-risk advantage
  at demo scale (`quantum/resources.py:noise_limited_grover_power`).

## Reference

Rotello, Graf, Reynolds, Jones, Winkleblack, Jones —
*Calculating the expected value function of a two-stage stochastic
optimization program with a quantum algorithm*,
[arXiv:2402.15029](https://arxiv.org/abs/2402.15029).

## License

MIT — see [LICENSE](LICENSE).
