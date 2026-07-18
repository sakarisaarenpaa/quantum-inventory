"""Cost tables: censored-tail correction, dispatch indicator, first stage."""

import pytest

from quantum_inventory.cost_tables import (
    CostParams,
    all_store_tables,
    first_stage_cost,
    store_cost_table,
)
from quantum_inventory.demand_model import TailDistribution

PARAMS = CostParams(h0=0.1, h1=(0.15, 0.15, 0.15), Kd=1.0, ce=0.2, p=4.0, h=0.5)
TAIL = TailDistribution(values=(3, 4, 5, 6), probs=(0.55, 0.25, 0.12, 0.08))


def test_uncensored_bins_match_direct_formula():
    table = store_cost_table(y_i=1, store=0, params=PARAMS, tail=TAIL, n_levels=4, n_recourse=4)
    for b in range(3):  # bins 0..2 are exact demand levels
        for z in range(4):
            on_hand = 1 + z
            expected = (
                PARAMS.Kd * (z > 0)
                + PARAMS.ce * z
                + PARAMS.p * max(b - on_hand, 0)
                + PARAMS.h * max(on_hand - b, 0)
            )
            assert table[b, z] == pytest.approx(expected, abs=1e-12)


def test_censored_bin_uses_tail_expectation():
    """Bin 3 entries must be E[cost | D >= 3] under the tail, not cost(D=3).

    This is pre-registered pitfall 1: using cost(D=3) understates shortage
    risk and biases the optimal DC reserve downward.
    """
    y_i = 0
    table = store_cost_table(y_i, 0, PARAMS, TAIL, n_levels=4, n_recourse=4)
    for z in range(4):
        on_hand = y_i + z
        pairs = list(zip(TAIL.values, TAIL.probs, strict=True))
        exp_short = sum(p * max(v - on_hand, 0) for v, p in pairs)
        exp_hold = sum(p * max(on_hand - v, 0) for v, p in pairs)
        expected = PARAMS.Kd * (z > 0) + PARAMS.ce * z + PARAMS.p * exp_short + PARAMS.h * exp_hold
        assert table[3, z] == pytest.approx(expected, abs=1e-12)
        # and it must differ from the naive uncensored evaluation at D == 3
        naive = PARAMS.Kd * (z > 0) + PARAMS.ce * z + PARAMS.p * max(3 - on_hand, 0)
        assert table[3, z] > naive


def test_dispatch_charge_only_when_shipping():
    table = store_cost_table(2, 0, PARAMS, TAIL, n_levels=4, n_recourse=4)
    # difference between z=1 and z=0 at abundant stock (bin 0) is Kd + ce + h
    assert table[0, 1] - table[0, 0] == pytest.approx(PARAMS.Kd + PARAMS.ce + PARAMS.h, abs=1e-12)
    # z=2 adds only ce + h on top of z=1 (no second dispatch charge)
    assert table[0, 2] - table[0, 1] == pytest.approx(PARAMS.ce + PARAMS.h, abs=1e-12)


def test_all_store_tables_shape_and_first_stage_cost():
    tables = all_store_tables((2, 1, 0), PARAMS, TAIL, n_levels=4, n_recourse=4)
    assert tables.shape == (3, 4, 4)
    assert first_stage_cost(3, (2, 1, 0), PARAMS) == pytest.approx(
        0.1 * 3 + 0.15 * (2 + 1 + 0), abs=1e-12
    )
    with pytest.raises(ValueError):
        first_stage_cost(1, (1, 1), PARAMS)  # wrong number of stores


def test_cost_params_validation():
    with pytest.raises(ValueError):
        CostParams(h0=0.1, h1=(0.1,), Kd=1.0, ce=0.5, p=0.4, h=0.5)  # p <= ce
