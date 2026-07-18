"""Quantum components (Phases 2-4): state prep, H_Q, DQA, oracles, estimators.

Planned modules (see implementation plan Sec. 6):
    state_prep.py   V_xi (latent + conditional loaders); V_S; Dicke prep
    hamiltonian.py  H_Q diagonal decomposition; penalty term
    dqa.py          annealing schedule, U(theta, r)
    oracle.py       F_exact, F_sin (+ small-angle bias correction)
    estimators.py   canonical QAE, IQAE wrappers
    pipeline.py     A = F(U ⊗ I); end-to-end phi_hat(x); outer loop over x
"""
