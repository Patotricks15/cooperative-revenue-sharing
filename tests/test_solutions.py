import itertools

import pytest

from cooperative_revenue_sharing.game import coalition_value, default_game, retail_heavy_game
from cooperative_revenue_sharing.solutions import (
    excess,
    in_core,
    least_core,
    nucleolus,
    shapley_values,
)


def test_coalition_value_matches_hand_computation():
    game = default_game()
    v = game.characteristic_function()
    # Fabricante (40 units @ 2) meets Distribuidora demand of 25: 25 * (10 - 2) - 3 overhead.
    assert v[frozenset({"Fabricante", "Distribuidora"})] == pytest.approx(197.0)
    # Retailers alone have no capacity to sell.
    assert coalition_value({"Distribuidora", "Varejista"}, game) == 0.0


def test_shapley_values_satisfy_efficiency():
    game = default_game()
    players = game.players
    v = game.characteristic_function()
    phi = shapley_values(players, v)
    assert sum(phi.values()) == pytest.approx(v[frozenset(players)], abs=1e-9)


def test_shapley_unanimity_game_splits_equally_and_dummy_gets_zero():
    players = ["a", "b", "c", "dummy"]
    v = {frozenset(s): 0.0 for k in range(1, 5)
         for s in __import__("itertools").combinations(players, k)}
    v[frozenset(players[:3])] = 1.0
    v[frozenset(players)] = 1.0
    phi = shapley_values(players, v)
    assert phi["a"] == pytest.approx(1 / 3)
    assert phi["b"] == pytest.approx(1 / 3)
    assert phi["c"] == pytest.approx(1 / 3)
    assert phi["dummy"] == pytest.approx(0.0)


def test_core_allocation_satisfies_every_coalition_constraint():
    game = default_game()
    players = game.players
    v = game.characteristic_function()
    eps, least = least_core(players, v)
    assert eps <= 1e-7
    nuc = nucleolus(players, v)
    assert in_core(least, players, v)
    assert in_core(nuc, players, v)
    for s, dissatisfaction in excess(nuc, players, v).items():
        assert dissatisfaction <= 1e-6, s


def test_nucleolus_minimises_max_dissatisfaction_when_core_is_empty():
    game = retail_heavy_game()
    players = game.players
    v = game.characteristic_function()
    eps, _ = least_core(players, v)
    assert eps > 0  # the core is empty in this scenario
    nuc = nucleolus(players, v)
    assert max(excess(nuc, players, v).values()) == pytest.approx(eps, abs=1e-5)
    assert not in_core(nuc, players, v)
