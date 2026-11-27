"""Analysis helpers: full solution report per game, parameter sweeps, and random consortia."""

from __future__ import annotations

import numpy as np

from .game import ConsortiumGame, Market, Partner
from .solutions import core_bounds, in_core, least_core, nucleolus, shapley_values


def analyze(game: ConsortiumGame, with_nucleolus: bool = True) -> dict:
    """Shapley, core (via least-core LP), core ranges and nucleolus for one game."""
    players = game.players
    v = game.characteristic_function()
    phi = shapley_values(players, v)
    eps, least_alloc = least_core(players, v)
    bounds = core_bounds(players, v)
    nuc = nucleolus(players, v) if with_nucleolus else None
    return {
        "grand_value": v[frozenset(players)],
        "shapley": phi,
        "least_core_eps": eps,
        "core_nonempty": eps <= 1e-7,
        "core_bounds": bounds,
        "nucleolus": nuc,
        "shapley_in_core": in_core(phi, players, v),
        "nucleolus_in_core": in_core(nuc, players, v) if nuc is not None else None,
    }


def sweep_partner_cost(game: ConsortiumGame, partner: str, unit_costs) -> list[dict]:
    """Vary one partner's unit cost and record the solution concepts at each point."""
    rows = []
    for c in unit_costs:
        res = analyze(game.with_partner_cost(partner, float(c)))
        rows.append({"parameter": float(c), **_flatten(res)})
    return rows


def sweep_overhead(game: ConsortiumGame, overheads) -> list[dict]:
    """Vary the coordination overhead per extra member and record solution concepts."""
    rows = []
    for f in overheads:
        res = analyze(game.with_overhead(float(f)))
        rows.append({"parameter": float(f), **_flatten(res)})
    return rows


def _flatten(res: dict) -> dict:
    out = {"grand_value": res["grand_value"],
           "least_core_eps": res["least_core_eps"],
           "core_nonempty": res["core_nonempty"],
           "shapley_in_core": res["shapley_in_core"],
           "nucleolus_in_core": res["nucleolus_in_core"]}
    for p, val in res["shapley"].items():
        out[f"shapley_{p}"] = val
    for p, val in (res["nucleolus"] or {}).items():
        out[f"nucleolus_{p}"] = val
    if res["core_bounds"] is not None:
        for p, (lo, hi) in res["core_bounds"].items():
            out[f"core_min_{p}"] = lo
            out[f"core_max_{p}"] = hi
    return out


def grid_least_core(game: ConsortiumGame, partner: str, unit_costs, overheads) -> list[dict]:
    """Least-core epsilon over a grid of one partner's unit cost and the overhead."""
    rows = []
    for f in overheads:
        for c in unit_costs:
            g = game.with_partner_cost(partner, float(c)).with_overhead(float(f))
            v = g.characteristic_function()
            eps, _ = least_core(g.players, v)
            rows.append({"overhead": float(f), "unit_cost": float(c), "least_core_eps": eps,
                         "core_nonempty": eps <= 1e-7})
    return rows


def sample_consortium(rng: np.random.Generator, n_producers: int = 2,
                      n_retailers: int = 2) -> ConsortiumGame:
    """Draw one random consortium from the simulation's assumed parameter ranges."""
    producers = [
        Partner(f"Produtor{i + 1}", capacity=float(rng.uniform(20, 60)),
                unit_cost=float(rng.uniform(1, 8)))
        for i in range(n_producers)
    ]
    retailers = [
        Partner(f"Varejo{i + 1}", demand=float(rng.uniform(20, 60)))
        for i in range(n_retailers)
    ]
    market = Market(price=float(rng.uniform(8, 12)),
                    overhead_per_extra_member=float(rng.uniform(0, 8)))
    return ConsortiumGame(partners=tuple(producers + retailers), market=market)


def monte_carlo(n_games: int = 500, seed: int = 2026) -> list[dict]:
    """Simulate random consortia and record core nonemptiness and whether the Shapley
    value is in the core (the nucleolus is skipped here for speed)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_games):
        game = sample_consortium(rng)
        res = analyze(game, with_nucleolus=False)
        rows.append({
            "game": k,
            "grand_value": res["grand_value"],
            "overhead": game.market.overhead_per_extra_member,
            "least_core_eps": res["least_core_eps"],
            "core_nonempty": res["core_nonempty"],
            "shapley_in_core": res["shapley_in_core"],
        })
    return rows
