"""Stable revenue sharing in a simulated cooperative consortium game."""

from .game import ConsortiumGame, Market, Partner, consortium_characteristic_function, default_game
from .solutions import core_bounds, in_core, least_core, nucleolus, shapley_values

__version__ = "0.1.0"

__all__ = [
    "ConsortiumGame",
    "Market",
    "Partner",
    "consortium_characteristic_function",
    "default_game",
    "core_bounds",
    "in_core",
    "least_core",
    "nucleolus",
    "shapley_values",
]
