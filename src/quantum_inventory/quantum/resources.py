"""Resource model for the full algorithm (used by experiments/06_resources.py).

Closed-form qubit and CX-gate counts for one evaluation of phi_hat(x) with
the xy (constraint-preserving) variant and IQAE, parameterized by measured
constants from transpiled circuits at demo scale plus the scaling anchors
measured in Phases 3-4:

- annealing time: the Phase-3 fit at baseline (n_y = 12 recourse+slack
  qubits) reached delta/phi ~ 9% at T = 256 ~ 1.8 * n_y^2; the 'poly'
  regime extrapolates T = 1.8 n_y^2 (structured-problem hypothesis, paper
  Sec. 2.3), the 'worst' regime uses T = 2^(n_y/2) (unstructured-search
  bound).  Phase 4 adds the caveat that T must be budgeted for the LARGEST
  candidate's recourse space, since delta is x-dependent.
- oracle calls: IQAE needs M ~ pi/(4 eps_a) Grover applications at
  amplitude precision eps_a; the F_sin calibration compresses phi into
  a - 1/2 = c*phi with c = angle_budget / q_max, so a RELATIVE phi target
  eps_rel costs eps_a = c * eps_rel * phi.  Both q_max and phi scale
  linearly with N (per-store costs are bounded), so M is INDEPENDENT of
  the number of stores and of |Omega| — the scenario-count independence
  claim, now with the oracle-calibration constant made explicit.

All per-store gate constants are for L = Z = 4 (2 demand qubits, 3 unary
recourse qubits per store).  The Dicke preparation is counted with the
Bärtschi-Eidenbenz linear construction (paper ref [57]), not the generic
isometry synthesis used for simulation convenience.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, comb, log2, pi, sqrt


@dataclass(frozen=True)
class ResourceParams:
    """Measured / analytic constants (defaults from this repo's circuits)."""

    cx_per_cond_loader: int = 236     # measured: 2-qubit loader, 3 latent controls (K=8)
    cx_per_store_diagonal: int = 62   # DiagonalGate on 5 qubits (32 entries)
    cx_per_xxplusyy: int = 2
    cx_per_dicke_unit: int = 5        # Bärtschi-Eidenbenz ~5 CX per (n * k)
    cx_per_fsin_store: int = 62       # UCRY, 5 controls
    q_store_max: float = 10.92        # max per-store second-stage cost (baseline)
    phi_per_store: float = 0.89       # typical per-store expected cost (baseline)
    t_poly_prefactor: float = 1.8     # Phase-3 anchor: T = 1.8 n_y^2 for ~10% delta/phi
    angle_budget: float = 0.5


def qubit_count(n_stores: int, n_levels: int, n_recourse: int, n_states: int, y0: int) -> int:
    """System qubits for the xy variant + F_sin ancilla (no QPE register)."""
    return (
        n_stores * int(log2(n_levels))
        + n_stores * (n_recourse - 1)
        + y0
        + ceil(log2(n_states))
        + 1
    )


def recourse_register_size(n_stores: int, n_recourse: int, y0: int) -> int:
    """n_y: the mixed register (unary recourse + slack) the annealer works on."""
    return n_stores * (n_recourse - 1) + y0


def annealing_layers(n_y: int, regime: str, p: ResourceParams) -> float:
    """T for ~10% relative residual: polynomial hypothesis vs worst case."""
    if regime == "poly":
        return p.t_poly_prefactor * n_y**2
    if regime == "worst":
        return float("inf") if n_y > 2000 else 2.0 ** (n_y / 2)
    raise ValueError(f"unknown regime {regime!r}")


def grover_applications(eps_rel: float, p: ResourceParams) -> float:
    """IQAE Grover count for a RELATIVE phi precision — N-independent.

    eps_a = c * eps_phi with c = angle_budget / q_max and both q_max ~
    N * q_store_max and phi ~ N * phi_per_store linear in N, so N cancels.
    """
    c_times_phi = p.angle_budget * p.phi_per_store / p.q_store_max
    return pi / (4.0 * eps_rel * c_times_phi)


# ---- Phase 7: noise-limited amplitude estimation --------------------------
# Measured constants (see experiments/10_noise.py).  Gate-local cx
# depolarizing at rate p2 damps the Grover oscillation exponentially at
# lam = DEPOL_ALPHA * p2 * cx-per-A-application; CX_PER_A_UNIT_TAIL is the
# transpiled CX(Q)/2 of the N=3 tail chain in the u/cx basis.
CX_PER_A_UNIT_TAIL = 19385
DEPOL_ALPHA = 0.84    # Phase-7: exact density-matrix fit at debug_small scale
                      # (0.840-0.850 across six rates); baseline trajectory
                      # endorsement 0.71 +- ~0.3 (15-qubit chain, 100 traj/point)


def max_grover_power(lam: float, c: float = 1.0) -> int:
    """Largest useful power under damping lam: total damping <= c per circuit.

    k_max = max(0, floor((c / lam - 1) / 2)); beyond it the oscillation
    amplitude e^{-lam(2k+1)} is spent and extra depth buys ~nothing.
    """
    if lam <= 0:
        raise ValueError("lam must be positive; pass an explicit k_max when noiseless")
    return max(0, int((c / lam - 1.0) / 2.0))


def noise_limited_grover_power(
    p2: float,
    cx_per_unit: float = CX_PER_A_UNIT_TAIL,
    alpha: float = DEPOL_ALPHA,
    c: float = 1.0,
) -> int:
    """Max useful Grover power before damping spends the oscillation.

    :func:`max_grover_power` at lam = alpha * p2 * cx_per_unit; k_max = 0
    means QAE degrades to ancilla Monte Carlo (the 1/sqrt(M) rate).
    """
    lam = alpha * p2 * cx_per_unit
    if lam <= 0:
        raise ValueError("p2, alpha and cx_per_unit must be positive")
    return max_grover_power(lam, c)


def noise_limited_amplitude_error(queries: int, k_max: int, a: float) -> float:
    """Depth-capped Cramer-Rao floor sqrt(a(1-a) / (M (2 k_max + 1))).

    Interpolates between the Monte Carlo rate (k_max = 0) and the noiseless
    1/M regime as the depth cap grows with gate fidelity.
    """
    return sqrt(a * (1.0 - a) / (queries * (2.0 * k_max + 1.0)))


@dataclass(frozen=True)
class ResourceEstimate:
    n_stores: int
    y0: int
    qubits: int
    n_y: int
    cx_state_prep: float          # V_xi + Dicke
    cx_per_layer: float
    layers_poly: float
    layers_worst: float
    grover_apps: float
    cx_total_poly: float          # full IQAE evaluation, poly annealing regime
    cx_total_worst: float


_DEFAULT_PARAMS = ResourceParams()


def estimate(
    n_stores: int,
    n_states: int = 8,
    n_levels: int = 4,
    n_recourse: int = 4,
    y0: int | None = None,
    eps_rel: float = 0.01,
    mixer: str = "full",
    params: ResourceParams = _DEFAULT_PARAMS,
) -> ResourceEstimate:
    """Resources for one phi_hat(x) evaluation at N stores.

    ``mixer='full'`` uses the paper's all-pairs SWAP network, O(n_y^2) CX per
    layer; ``mixer='ring'`` the linear-depth alternative, O(n_y).
    """
    y0 = ceil(n_stores / 3) if y0 is None else y0
    n_y = recourse_register_size(n_stores, n_recourse, y0)
    cx_vxi = n_stores * n_states * params.cx_per_cond_loader
    cx_dicke = params.cx_per_dicke_unit * n_y * y0
    if mixer == "full":
        cx_mixer = comb(n_y, 2) * params.cx_per_xxplusyy
    elif mixer == "ring":
        cx_mixer = n_y * params.cx_per_xxplusyy
    else:
        raise ValueError(f"unknown mixer {mixer!r}")
    cx_layer = n_stores * params.cx_per_store_diagonal + cx_mixer
    t_poly = annealing_layers(n_y, "poly", params)
    t_worst = annealing_layers(n_y, "worst", params)
    cx_fsin = n_stores * params.cx_per_fsin_store
    m = grover_applications(eps_rel, params)

    def total(t: float) -> float:
        cx_a = cx_vxi + cx_dicke + t * cx_layer + cx_fsin
        # one Grover application ~ 2 |A| + reflections (~2 n_y multi-controls)
        return m * (2.0 * cx_a + 60.0 * qubit_count(n_stores, n_levels,
                                                    n_recourse, n_states, y0))

    return ResourceEstimate(
        n_stores=n_stores,
        y0=y0,
        qubits=qubit_count(n_stores, n_levels, n_recourse, n_states, y0),
        n_y=n_y,
        cx_state_prep=cx_vxi + cx_dicke,
        cx_per_layer=cx_layer,
        layers_poly=t_poly,
        layers_worst=t_worst,
        grover_apps=m,
        cx_total_poly=total(t_poly),
        cx_total_worst=total(t_worst),
    )
