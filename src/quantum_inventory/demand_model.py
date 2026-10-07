"""Latent common-factor mixture model for correlated store demand.

K latent "market states" (e.g. quiet / normal / busy / promo-spike); store
demands are conditionally independent given the latent state.  This is the
natural discrete copula-like structure: it produces genuine tail dependence
(all stores spike together in the promo state) and maps directly onto the
quantum state-preparation circuit V_xi = (latent loader) followed by
per-store conditional loaders.

A single knob ``rho`` in [0, 1] interpolates every conditional pmf between the
mixture marginal (rho = 0: all states identical, stores independent) and the
fully state-specific pmfs (rho = 1: maximal common-factor dependence).  The
construction keeps the per-store *marginal* distribution invariant in rho, so
correlation sweeps are not confounded by marginal shifts.

Censoring: the top demand bin ``L-1`` means "L-1 or more units".  The
conditional distribution of true demand within that bin (the tail) is shared
across latent states and stores, which keeps per-store cost tables
state-independent while remaining exact (see ``cost_tables``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

_ATOL = 1e-9


@dataclass(frozen=True)
class TailDistribution:
    """Conditional distribution of true demand given the censored top bin.

    ``values[j]`` are integer demand levels (all >= the censored bin index) and
    ``probs[j]`` their conditional probabilities.
    """

    values: tuple[int, ...]
    probs: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.probs):
            raise ValueError("values and probs must have equal length")
        if abs(sum(self.probs) - 1.0) > _ATOL:
            raise ValueError(f"tail probs must sum to 1, got {sum(self.probs)}")
        if any(p < 0 for p in self.probs):
            raise ValueError("tail probs must be non-negative")
        if list(self.values) != sorted(set(self.values)):
            raise ValueError("tail values must be strictly increasing integers")

    @property
    def mean(self) -> float:
        return float(np.dot(self.values, self.probs))

    def expected_shortfall(self, on_hand: int) -> float:
        """E[(D - on_hand)^+] for tail-distributed demand D."""
        pairs = zip(self.values, self.probs, strict=True)
        return float(sum(p * max(v - on_hand, 0) for v, p in pairs))

    def expected_excess(self, on_hand: int) -> float:
        """E[(on_hand - D)^+] for tail-distributed demand D."""
        pairs = zip(self.values, self.probs, strict=True)
        return float(sum(p * max(on_hand - v, 0) for v, p in pairs))


@dataclass(frozen=True)
class LatentMixtureDemand:
    """Joint demand of N stores under a K-state latent common-factor mixture.

    Attributes
    ----------
    weights:
        Latent state probabilities, shape (K,).
    cond_pmfs:
        Conditional pmf of the *binned* demand per state and store,
        shape (K, N, L); ``cond_pmfs[k, i]`` is the pmf of store i's demand
        bin given latent state k.
    tail:
        Within-bin distribution of true demand for the censored top bin.
    """

    weights: np.ndarray
    cond_pmfs: np.ndarray
    tail: TailDistribution

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        c = np.asarray(self.cond_pmfs, dtype=float)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "cond_pmfs", c)
        if w.ndim != 1 or c.ndim != 3 or c.shape[0] != w.shape[0]:
            raise ValueError(f"shape mismatch: weights {w.shape}, cond_pmfs {c.shape}")
        if abs(w.sum() - 1.0) > _ATOL or (w < 0).any():
            raise ValueError("latent weights must be a probability vector")
        if np.abs(c.sum(axis=2) - 1.0).max() > _ATOL or (c < 0).any():
            raise ValueError("every conditional pmf must sum to 1 and be non-negative")
        if min(self.tail.values) < self.n_levels - 1:
            raise ValueError("tail values must lie at or above the censored bin index")

    # ------------------------------------------------------------------ shape
    @property
    def n_states(self) -> int:
        return self.weights.shape[0]

    @property
    def n_stores(self) -> int:
        return self.cond_pmfs.shape[1]

    @property
    def n_levels(self) -> int:
        return self.cond_pmfs.shape[2]

    @property
    def bin_values(self) -> np.ndarray:
        """Numeric value of each bin: 0..L-2 exactly, tail mean for bin L-1."""
        vals = np.arange(self.n_levels, dtype=float)
        vals[-1] = self.tail.mean
        return vals

    # ------------------------------------------------------------ construction
    @classmethod
    def from_states(
        cls,
        weights: np.ndarray,
        state_pmfs: np.ndarray,
        tail: TailDistribution,
        n_stores: int,
        rho: float,
    ) -> LatentMixtureDemand:
        """Build the model from per-state pmfs shared across stores.

        The effective conditional pmf at correlation knob ``rho`` is
        ``(1 - rho) * base + rho * state_pmf`` with ``base`` the mixture
        marginal, so the per-store marginal equals ``base`` for every rho.
        """
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        w = np.asarray(weights, dtype=float)
        s = np.asarray(state_pmfs, dtype=float)
        base = w @ s
        eff = (1.0 - rho) * base[None, :] + rho * s
        cond = np.broadcast_to(eff[:, None, :], (w.shape[0], n_stores, s.shape[1])).copy()
        return cls(weights=w, cond_pmfs=cond, tail=tail)

    # ------------------------------------------------------------ distribution
    def joint_pmf(self) -> np.ndarray:
        """Exact joint pmf over binned demand, shape (L,) * N."""
        joint = np.zeros((self.n_levels,) * self.n_stores)
        for k in range(self.n_states):
            factor = np.array([1.0])
            for i in range(self.n_stores):
                factor = np.multiply.outer(factor, self.cond_pmfs[k, i])
            joint += self.weights[k] * factor[0]
        return joint

    def scenarios(self) -> tuple[np.ndarray, np.ndarray]:
        """All demand scenarios and their probabilities.

        Returns ``(bins, probs)`` with ``bins`` of shape (L**N, N) in
        lexicographic order and ``probs`` the matching joint probabilities.
        """
        bins = np.array(list(product(range(self.n_levels), repeat=self.n_stores)), dtype=int)
        probs = self.joint_pmf().reshape(-1)
        return bins, probs

    def marginal(self, store: int) -> np.ndarray:
        """Marginal pmf of one store's binned demand, shape (L,)."""
        return self.weights @ self.cond_pmfs[:, store, :]

    def true_marginal_pmf(self, store: int) -> np.ndarray:
        """Marginal pmf of *uncensored* demand 0..max(tail.values), shape (max+1,)."""
        binned = self.marginal(store)
        out = np.zeros(max(self.tail.values) + 1)
        out[: self.n_levels - 1] = binned[: self.n_levels - 1]
        for v, p in zip(self.tail.values, self.tail.probs, strict=True):
            out[v] += binned[-1] * p
        return out

    def pairwise_correlation(self) -> float:
        """Average Pearson correlation of bin values across store pairs."""
        vals = self.bin_values
        means_k = self.cond_pmfs @ vals                      # (K, N)
        second_k = self.cond_pmfs @ vals**2                  # (K, N)
        mean = self.weights @ means_k                        # (N,)
        var = self.weights @ second_k - mean**2              # (N,)
        corrs = []
        for i in range(self.n_stores):
            for j in range(i + 1, self.n_stores):
                cov = self.weights @ (means_k[:, i] * means_k[:, j]) - mean[i] * mean[j]
                corrs.append(cov / np.sqrt(var[i] * var[j]))
        return float(np.mean(corrs)) if corrs else 0.0

    # ---------------------------------------------------------------- sampling
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw ``size`` joint binned-demand samples, shape (size, N)."""
        ks = rng.choice(self.n_states, size=size, p=self.weights)
        u = rng.random((size, self.n_stores))
        cdfs = np.cumsum(self.cond_pmfs, axis=2)             # (K, N, L)
        bins = (u[:, :, None] > cdfs[ks]).sum(axis=2).astype(int)
        # cdf[-1] can round to just below 1 (e.g. 1 - 3e-16 on the baseline
        # at some rho) while u can be as large as 1 - 2^-53; clamp so such a
        # draw lands in the top bin instead of the nonexistent bin L.
        return np.minimum(bins, self.n_levels - 1)

    def bins_from_uniforms(self, u01: np.ndarray) -> np.ndarray:
        """Map uniforms on [0,1)^(1+N) to joint demand bins, shape (M, N).

        Column 0 selects the latent state by inverse CDF of ``weights``;
        columns 1..N select each store's bin by inverse CDF of that state's
        conditional pmf.  Uses the same ``>`` convention as ``sample``, so
        i.i.d. uniforms through this map reproduce ``joint_pmf()`` exactly —
        it is the shared measure-preserving map for the QMC and antithetic
        estimators, which substitute structured point sets for the uniforms.

        Note: inverse-CDF coupling is monotone in the *ordering* of latent
        states, so antithetic pairing (u -> 1-u) is effective when states are
        severity-ordered (as in the shipped configs: quiet .. promo).
        """
        u = np.asarray(u01, dtype=float)
        if u.ndim != 2 or u.shape[1] != 1 + self.n_stores:
            raise ValueError(
                f"expected uniforms of shape (M, {1 + self.n_stores}), got {u.shape}"
            )
        ks = (u[:, :1] > np.cumsum(self.weights)[None, :]).sum(axis=1)
        ks = np.minimum(ks, self.n_states - 1)               # guard u == 1.0 edge
        cdfs = np.cumsum(self.cond_pmfs, axis=2)             # (K, N, L)
        bins = (u[:, 1:, None] > cdfs[ks]).sum(axis=2).astype(int)
        return np.minimum(bins, self.n_levels - 1)           # guard u == 1.0 edge
