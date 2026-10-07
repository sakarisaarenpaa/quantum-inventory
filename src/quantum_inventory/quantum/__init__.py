"""Quantum components: state prep, H_Q, DQA, oracles, estimators, noise.

    state_prep.py   V_xi (latent + conditional loaders)
    hamiltonian.py  H_Q diagonal decomposition; penalty term
    dqa.py          digitized annealing; Dicke initial state
    oracle.py       F_exact, F_thresh, F_sin (+ small-angle bias correction)
    pipeline.py     A = F(U ⊗ I) and Q; end-to-end phi_hat(x); outer loop over x
    estimators.py   canonical QAE, IQAE
    mlae.py         depth-capped, noise-aware maximum-likelihood AE
    noise.py        cx depolarizing model; damping-law calibration
    resources.py    closed-form qubit / CX counts (no qiskit dependency)
"""
