"""Load problem instances from ``config/instances.yaml`` into typed objects."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .cost_tables import CostParams
from .demand_model import LatentMixtureDemand, TailDistribution

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "instances.yaml"


@dataclass(frozen=True)
class Instance:
    """One fully specified problem instance."""

    name: str
    total_stock: int
    n_recourse: int
    params: CostParams
    model: LatentMixtureDemand


def load_instance(
    name: str = "baseline",
    path: Path | str = DEFAULT_CONFIG,
    rho: float | None = None,
) -> Instance:
    """Load an instance by name; ``rho`` overrides the configured correlation."""
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if name not in raw:
        raise KeyError(f"instance {name!r} not in {path} (have: {sorted(raw)})")
    spec = raw[name]
    costs = spec["costs"]
    params = CostParams(
        h0=float(costs["h0"]),
        h1=tuple(float(v) for v in costs["h1"]),
        Kd=float(costs["Kd"]),
        ce=float(costs["ce"]),
        p=float(costs["p"]),
        h=float(costs["h"]),
    )
    if len(params.h1) != spec["n_stores"]:
        raise ValueError(f"h1 has {len(params.h1)} entries for {spec['n_stores']} stores")
    dem = spec["demand"]
    tail = TailDistribution(
        values=tuple(int(v) for v in dem["tail"]["values"]),
        probs=tuple(float(p) for p in dem["tail"]["probs"]),
    )
    model = LatentMixtureDemand.from_states(
        weights=np.asarray(dem["latent_weights"], dtype=float),
        state_pmfs=np.asarray(dem["state_pmfs"], dtype=float),
        tail=tail,
        n_stores=int(spec["n_stores"]),
        rho=float(dem["rho"] if rho is None else rho),
    )
    if model.n_levels != spec["demand_levels"]:
        raise ValueError("state_pmfs width disagrees with demand_levels")
    return Instance(
        name=name,
        total_stock=int(spec["total_stock"]),
        n_recourse=int(spec["recourse_levels"]),
        params=params,
        model=model,
    )
