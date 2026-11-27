"""Simulated consortium game: characteristic function over coalitions.

The consortium is a small supply chain. Producers hold capacity (units) at a
constant unit cost and sell nothing directly. Retailers hold captive customer
demand and buy from whichever producers belong to the same coalition. A
coalition sells at a common unit price, dispatches its cheapest capacity first,
serves at most the total demand of its retailers, keeps only units with a
positive margin, and pays a coordination overhead for each member beyond the
first. A coalition without both a producer and a retailer earns nothing.

All numbers are assumptions of the simulation, not observed data.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations

CharacteristicFunction = dict  # frozenset[str] -> float (nonempty coalitions)


@dataclass(frozen=True)
class Partner:
    """A producer has capacity and unit cost; a retailer has demand (both may be 0)."""

    name: str
    capacity: float = 0.0
    unit_cost: float = 0.0
    demand: float = 0.0


@dataclass(frozen=True)
class Market:
    price: float
    overhead_per_extra_member: float


@dataclass(frozen=True)
class ConsortiumGame:
    partners: tuple[Partner, ...]
    market: Market = field(default_factory=lambda: Market(10.0, 3.0))

    @property
    def players(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.partners)

    def with_partner_cost(self, name: str, unit_cost: float) -> "ConsortiumGame":
        partners = tuple(
            replace(p, unit_cost=unit_cost) if p.name == name else p for p in self.partners
        )
        return replace(self, partners=partners)

    def with_overhead(self, overhead: float) -> "ConsortiumGame":
        return replace(self, market=replace(self.market, overhead_per_extra_member=overhead))

    def characteristic_function(self) -> CharacteristicFunction:
        return consortium_characteristic_function(self)


def coalition_value(coalition, game: ConsortiumGame) -> float:
    """Best profit a coalition can secure alone, floored at zero."""
    members = set(coalition)
    selected = [p for p in game.partners if p.name in members]
    producers = sorted((p.unit_cost, p.capacity) for p in selected if p.capacity > 0)
    total_demand = sum(p.demand for p in selected)
    budget = min(total_demand, sum(cap for _, cap in producers))
    gross = 0.0
    for unit_cost, capacity in producers:
        margin = game.market.price - unit_cost
        if margin <= 0 or budget <= 0:
            break
        sold = min(capacity, budget)
        gross += sold * margin
        budget -= sold
    overhead = game.market.overhead_per_extra_member * max(len(members) - 1, 0)
    return max(0.0, gross - overhead)


def consortium_characteristic_function(game: ConsortiumGame) -> CharacteristicFunction:
    """Return v(S) for every nonempty coalition S of the game's partners."""
    players = game.players
    if len(set(players)) != len(players):
        raise ValueError("partner names must be unique")
    v: CharacteristicFunction = {}
    for k in range(1, len(players) + 1):
        for combo in combinations(players, k):
            v[frozenset(combo)] = coalition_value(combo, game)
    return v


def default_game() -> ConsortiumGame:
    """Base-case assumptions: 2 producers, 2 retailers; Varejista's demand exceeds the
    Fabricante's capacity, so cross-trading between pairs creates value."""
    return ConsortiumGame(
        partners=(
            Partner("Fabricante", capacity=40.0, unit_cost=2.0),
            Partner("Fornecedor", capacity=30.0, unit_cost=3.5),
            Partner("Distribuidora", demand=25.0),
            Partner("Varejista", demand=45.0),
        ),
        market=Market(price=10.0, overhead_per_extra_member=3.0),
    )


def retail_heavy_game() -> ConsortiumGame:
    """Comparison scenario: Distribuidora's demand is larger, so pairs match locally
    and the grand coalition's overhead makes the core empty."""
    base = default_game()
    partners = tuple(
        replace(p, demand=50.0) if p.name == "Distribuidora"
        else replace(p, demand=30.0) if p.name == "Varejista" else p
        for p in base.partners
    )
    return replace(base, partners=partners)
