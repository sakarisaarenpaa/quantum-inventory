# quantum-inventory

A small research codebase that asks one question: if you had a good quantum
computer, could it help decide how much stock to hold back at a warehouse
versus pushing it out to stores?

It reimplements the algorithm from Rotello et al.,
[*Calculating the expected value function of a two-stage stochastic
optimization program with a quantum algorithm*](https://arxiv.org/abs/2402.15029)
(originally for power-grid unit commitment) and applies it to retail
inventory where store demand is correlated. Every quantum circuit is
simulated on a normal computer with Qiskit Aer, and every quantum result is
checked against an exact classical answer.

Short version of what we found:

- The quantum estimator converges to the right answer and at the expected
  faster rate (error ~ 1/M instead of 1/√M for M samples).
- For the plain expected cost, a good classical method (randomized
  quasi-Monte Carlo) matches that rate on this problem, so there is no
  quantum advantage there.
- For a tail-risk number ("how likely is a really bad day?"), the classical
  tricks stop working and the quantum estimator keeps its edge.
- Keeping that edge needs two-qubit gate errors around 2×10⁻⁷, roughly
  4,000 times better than current hardware.

## The problem

One distribution center (DC) and N stores sell one slow-moving product over
one period. You have `S` units in total. Before demand is known you decide
how many to keep at the DC (`y0`) and how many to send to each store (`y_i`).

Then demand shows up. If a store runs short, you can ship extra units from
the DC reserve (`z_i`), paying a fixed charge per truck (`Kd`) plus a
per-unit cost (`ce`). Whatever is still short costs `p` per unit; whatever is
left over costs `h` per unit. The cost after demand `xi` is revealed is

```
Q(x, xi) = min_z  sum_i [ Kd*1[z_i>0] + ce*z_i + p*(xi_i - y_i - z_i)^+ + h*(y_i + z_i - xi_i)^+ ]
           s.t.   sum_i z_i <= y0
```

and the goal is to pick `x = (y0, y)` minimizing first-stage holding cost
plus `phi(x) = E[Q(x, xi)]`.

Two things make this harder than a textbook newsvendor problem:

- The fixed truck charge `Kd` turns the second stage into a small
  combinatorial problem.
- Store demands move together. A hidden "market state" (quiet, normal, busy,
  promo) drives all stores at once, and the knob `rho` goes from independent
  stores (0) to strongly linked ones (1) without changing any single store's
  demand distribution.

Demand per store is binned to `{0, 1, 2, 3+}`. The top bin is open-ended, so
its cost uses the expected cost given demand is at least 3, not the cost at
exactly 3. That correction lives in one place (`cost_tables.py`) and both the
classical and quantum code use it.

## How it works

The quantum part estimates `phi(x)` for one candidate `x`. A classical loop
tries the candidates and keeps the cheapest.

| Piece | File | What it does |
|---|---|---|
| Demand loader | `quantum/state_prep.py` | Loads the correlated demand distribution into qubits. Cost grows linearly with the number of stores, not with the 4^N possible scenarios. |
| Cost Hamiltonian | `quantum/hamiltonian.py` | Encodes the per-store cost tables as diagonal operators. |
| Annealer (DQA) | `quantum/dqa.py` | Finds the best recourse shipment `z` for every demand scenario at once. Two versions: a penalty version, and one that only ever visits shipments the DC can actually supply. |
| Cost oracle | `quantum/oracle.py` | Writes the cost into the amplitude of one extra qubit. One exact (but exponentially expensive) version for checking, one cheap approximate version with a known bias that we correct afterwards. |
| Amplitude estimation | `quantum/estimators.py`, `quantum/mlae.py` | Reads that amplitude out with canonical QAE, iterative QAE, or a depth-limited maximum-likelihood version that accounts for noise. |
| Glue | `quantum/pipeline.py` | Assembles the full circuit for a candidate and runs the outer optimization loop. |
| Noise | `quantum/noise.py` | Adds two-qubit depolarizing noise and fits how fast it washes out the signal. |
| Resource counts | `quantum/resources.py` | Qubit and gate estimates out to 1,000 stores. |
| Classical baselines | `classical/` | Exact enumeration (the ground truth), plain Monte Carlo, and variance-reduced Monte Carlo (antithetic, control variates, randomized QMC). |

## Setup

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[quantum,dev]"
pytest
```

Install in editable mode (`-e`): `load_instance` reads
`config/instances.yaml` relative to the source tree.

The classical code only needs numpy, scipy and pyyaml. The `quantum` extra
adds qiskit, qiskit-aer and qiskit-algorithms.

## Quick example

```python
from quantum_inventory.config import load_instance
from quantum_inventory.classical.exact import solve

inst = load_instance("baseline", rho=0.5)
sol = solve(inst.model, inst.params, inst.total_stock, inst.n_recourse, y_max=3)
print(sol.best)   # best (y0, y) and its cost breakdown
```

There are two instances in `config/instances.yaml`: `baseline` (3 stores,
4 demand bins) and `debug_small` (2 stores, binary demand, about 8 qubits),
which is handy for fast experiments.

## Running the experiments

There is one script per figure in `experiments/`, numbered to match it.
Each one writes a CSV to `results/` (not checked in). The plotting script
then draws the figures in `figures/` from those CSVs:

```bash
python experiments/09_tail_risk.py        # compute one experiment
python experiments/plot_figures.py        # draw every figure whose data exists
python experiments/plot_figures.py 09     # or just one
```

`figures/README.md` says what each figure shows. Run times are rough and
only listed where measured.

| Script | What it computes | Time |
|---|---|---|
| `00_exact_surface.py` | Exact cost of every allocation; best DC reserve vs `rho` (no figure) | seconds |
| `01_pooling_vs_correlation.py` | Value of holding stock at the DC as correlation rises | seconds |
| `02_qae_vs_mc.py` | Iterative QAE (1/M) vs Monte Carlo (1/√M) | ~25 min |
| `03_qae_histograms.py` | Canonical QAE vs Monte Carlo estimate distributions | ~25 s |
| `04_dqa_convergence.py` | How well the annealer converges, and how `Kd` makes it harder | ~20 min |
| `05_end_to_end.py` | Full pipeline and outer-loop argmin | ~30 min |
| `06_resources.py` | Gate counts at small N, extrapolated to 1,000 stores | ~9 min |
| `07_richardson.py` | Removing annealing bias by extrapolation | |
| `08_variance_reduction.py` | Stronger classical baselines vs QAE | |
| `09_tail_risk.py` | Tail probability `P(Q >= t)` | ~40 min |
| `10_noise.py` | How much gate noise the advantage can survive | ~3 h |

## Results in more detail

### Expected cost: classical QMC catches up

Plain Monte Carlo is the weakest classical opponent, so script 08 compares
QAE against better ones on the same instance, counting one demand sample as
one oracle call:

- **Antithetic variates** barely help (about 1.1× lower error). The cost is
  dominated by the rare promo state, and paired samples are only weakly
  anti-correlated (about −0.10).
- **Control variates**, using the cost without any recourse (whose mean is
  known exactly), cut the error about 2.5× but keep the 1/√M rate.
- **Randomized QMC** (scrambled Sobol points) improves the rate itself. Its
  measured slope is −0.81, the same as iterative QAE's −0.82. Combined with
  the control variate it gets lower error than QAE at the same call count
  (0.007 vs 0.012 at around 2–3k calls).

This isn't only because the problem is low-dimensional. Expected cost is a
sum of per-store costs, which QMC handles well, and it keeps a slope near
−0.8 with more than 10× gains even at 8–12 stores.

### Tail risk: where QAE still wins

Change the question to "what is the probability that cost exceeds `t`?"
(with `t` chosen so the answer is about 2%). That is the number you need for
chance constraints or value-at-risk. An indicator function like this is
exactly what QMC, control variates and antithetic sampling are bad at: at
N = 10 stores, QMC's gain drops to 1.2–1.6× and its slope to −0.55.

On the quantum side the probability *is* the amplitude, so nothing else in
the pipeline changes (`quantum/oracle.py:f_threshold_gate`). At N = 3, QAE
reaches error 9×10⁻⁵ at about 7k oracle calls (slope −0.87), where Monte
Carlo is at 1.4×10⁻³ and QMC at 4×10⁻⁴.

To make N = 10 tractable classically we solve the recourse with a dynamic
program (`classical/exact.py:recourse_cost_dp`); brute-force enumeration of
shipments grows exponentially with N.

### What noise does to that advantage

Two-qubit depolarizing noise at rate p₂ damps the Grover oscillation:

```
p(k) = b + (sin²((2k+1)θ) − b) · exp(−λ(2k+1)),   λ = α · p₂ · CX_A
```

where CX_A is the number of CNOTs per application of the state-preparation
circuit (about 19,385 for the 15-qubit tail-risk circuit). We fit α = 0.84
exactly with density-matrix simulation on `debug_small`, and noisy
trajectories on the full 15-qubit circuit agree (α ≈ 0.7 ± 0.3).

Damping limits how many Grover steps are useful (about 1/(2λ)), which pushes
the error rate back toward 1/√M. The noise-aware MLAE in `quantum/mlae.py`
works within that limit. Result: noisy QAE beats the QMC baseline from script 09 at
M = 32,768 only when p₂ is below about 2.4×10⁻⁷.

## Gotchas we hit

These each cost real debugging time. Tests guard all three.

1. **Multi-controlled X gates with idle qubits.** Qiskit's transpiler can
   build a bare multi-controlled X using a method that is only correct up to
   relative phases. Forward probabilities look fine, but Grover interference
   breaks and QAE quietly converges to the wrong value. The recourse writer
   builds its MCX as X-wrap + H·MCPhase(π)·H instead, which is
   phase-exact. See `test_writer_transpiles_phase_exactly` and
   `test_grover_rotation_law_at_baseline_scale`.

2. **Aer's noisy counts ignore the seed at 14+ qubits.** Gate fusion
   collapses sampling, so different seeds return identical counts. We sample
   from per-trajectory saved probabilities instead
   (`noise.py:trajectory_probabilities`).

3. **Fit the noise model over the depths you actually use.** The damping law
   is an approximation. Fitting it over all Grover depths makes it accurate
   at high depth, where there is no signal left, and inaccurate at low depth,
   where the estimator works. At p₂ = 10⁻⁵ that biased the estimate low by
   about 6×10⁻³ (true value 0.013). `fit_damping(..., k_max=...)` limits
   the fit range and cuts the worst residual from 0.076 to 0.011.

## Limitations

What this repo shows:

1. The quantum estimate converges to the exact answer from enumeration.
2. QAE converges at 1/M versus 1/√M for plain Monte Carlo (QMC closes that
   gap for expected cost, see above).
3. The quantum cost depends on register size and precision, not on the
   number of demand scenarios (4^N for N stores).
4. Qubit and gate estimates for this retail problem as it scales.

What it does not show:

- Any real-world speedup. The simulations run on a classical computer and
  get exponentially slower with size.
- Any advantage at demo scale. With 3 stores, a spreadsheet wins. The claims
  are about how things scale.
- Usefulness on today's hardware. Canonical QAE needs deep circuits, and the
  noise threshold above is far beyond current devices
  (`quantum/resources.py:noise_limited_grover_power`).

## Repository layout

```
config/instances.yaml     problem instances: costs, stock, demand model, rho
src/quantum_inventory/
  cost_tables.py          per-store cost tables, including the top-bin correction
  demand_model.py         correlated demand: joint pmf, sampling, rho knob
  config.py               YAML -> Instance
  classical/              exact solver, Monte Carlo, variance reduction
  quantum/                state prep, Hamiltonian, annealer, oracles, QAE, noise, resources
tests/                    unit tests and brute-force cross-checks
experiments/              one script per figure (NN_*.py), plus plot_figures.py
figures/                  the figures, with a README describing each
```

## Reference

Rotello, Graf, Reynolds, Jones, Winkleblack, Jones.
*Calculating the expected value function of a two-stage stochastic
optimization program with a quantum algorithm.*
[arXiv:2402.15029](https://arxiv.org/abs/2402.15029).

## License

MIT. See [LICENSE](LICENSE).
