"""Phase 1 Monte Carlo baseline: unbiasedness and 1/sqrt(M) convergence."""

import numpy as np
import pytest

from quantum_inventory.classical.exact import expected_value_function
from quantum_inventory.classical.monte_carlo import error_curve, estimate_phi
from quantum_inventory.config import load_instance
from quantum_inventory.cost_tables import all_store_tables


def setup_case():
    inst = load_instance("baseline")
    y = (2, 1, 1)
    y0 = 2
    tables = all_store_tables(y, inst.params, inst.model.tail, 4, inst.n_recourse)
    phi = expected_value_function(inst.model, tables, y0)
    return inst.model, tables, y0, phi


def test_mc_estimate_within_confidence_band():
    model, tables, y0, phi_exact = setup_case()
    rng = np.random.default_rng(11)
    est = estimate_phi(model, tables, y0, n_samples=20_000, rng=rng)
    assert est.phi_hat == pytest.approx(phi_exact, abs=4 * est.stderr)
    assert est.stderr < 0.05


def test_error_curve_shows_sqrt_m_convergence():
    """RMSE(M) must scale close to M^(-1/2) — the classical reference line."""
    model, tables, y0, phi_exact = setup_case()
    rng = np.random.default_rng(23)
    sizes = [64, 256, 1024, 4096]
    curve = error_curve(model, tables, y0, phi_exact, sizes, n_reps=200, rng=rng)
    logm = np.log(sizes)
    logerr = np.log([curve[m] for m in sizes])
    slope = np.polyfit(logm, logerr, 1)[0]
    assert -0.65 < slope < -0.35
