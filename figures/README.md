# Figures

Figure NN is computed by `experiments/NN_*.py` and drawn by
`experiments/plot_figures.py NN`.

| Figure | What it shows |
|---|---|
| [fig01](fig01_pooling_economics.png) | Holding stock at the DC is worth less as store demand becomes correlated, and only tail-heavy correlation changes the best reserve. |
| [fig02](fig02_estimator_convergence.png) | QAE error falls like 1/M, Monte Carlo like 1/√M, for the expected cost at the baseline optimum. |
| [fig03](fig03_qae_histograms.png) | Exact distribution of the QAE and Monte Carlo estimates at equal oracle-call budgets. |
| [fig04](fig04_dqa_convergence.png) | The quantum annealer's leftover error vs annealing time, dispatch charge and demand scenario. |
| [fig05](fig05_end_to_end.png) | The full quantum pipeline inside the optimization loop: estimated vs exact cost curve, and how often it picks the right allocation. |
| [fig06](fig06_resources.png) | Gate and qubit counts: loading demand grows linearly with stores; circuit depth is the bottleneck. |
| [fig07](fig07_extrapolated_surface.png) | Extrapolating in annealing time removes most of the annealer's bias. |
| [fig08](fig08_variance_reduction.png) | Better classical estimators (control variates, quasi-Monte Carlo) catch up with QAE on expected cost. |
| [fig09](fig09_tail_risk.png) | For tail risk P(Q ≥ t), quasi-Monte Carlo loses its edge and QAE keeps its faster rate. |
| [fig10](fig10_noise_frontier.png) | How much two-qubit gate noise the tail-risk advantage survives: p₂ ≲ 2.4×10⁻⁷. |
