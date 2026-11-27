"""Cooperative solution concepts for a finite TU game given as a characteristic function.

Players are names; a characteristic function maps frozensets of player names
to values. Every nonempty coalition must be present.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
from scipy.optimize import linprog

TOL = 1e-7


def _all_coalitions(players, include_grand=True):
    n = len(players)
    top = n if include_grand else n - 1
    for k in range(1, top + 1):
        for combo in combinations(players, k):
            yield frozenset(combo)


def _check_game(players, v):
    players = tuple(players)
    if len(players) < 1 or len(set(players)) != len(players):
        raise ValueError("players must be nonempty and unique")
    for s in _all_coalitions(players):
        if s not in v:
            raise ValueError(f"missing coalition value for {sorted(s)}")
    return players


def _indicator(players, coalition):
    return np.array([1.0 if p in coalition else 0.0 for p in players])


def shapley_values(players, v) -> dict[str, float]:
    """Exact Shapley value via the subset formula (fine for up to ~12 players)."""
    players = _check_game(players, v)
    n = len(players)
    phi = {}
    for i in players:
        others = [p for p in players if p != i]
        total = 0.0
        for k in range(n):
            weight = factorial(k) * factorial(n - k - 1) / factorial(n)
            for combo in combinations(others, k):
                s = frozenset(combo)
                v_s = v[s] if s else 0.0
                total += weight * (v[s | {i}] - v_s)
        phi[i] = total
    return phi


def _core_constraints(players, v, exclude_grand=True):
    """Return (A_ub, b_ub) for x(S) >= v(S) on proper coalitions (eps handled by caller)."""
    rows, rhs = [], []
    for s in _all_coalitions(players, include_grand=not exclude_grand):
        rows.append(-_indicator(players, s))
        rhs.append(-v[s])
    return np.array(rows), np.array(rhs)


def least_core(players, v):
    """Minimise eps s.t. x(S) >= v(S) - eps for all proper S, x(N) = v(N).

    Returns (eps, allocation). The core is nonempty iff eps <= 0.
    """
    players = _check_game(players, v)
    n = len(players)
    A_ub, b_ub = _core_constraints(players, v)
    # Append -eps column: -x(S) - eps <= -v(S)
    A_ub = np.hstack([A_ub, -np.ones((A_ub.shape[0], 1))])
    c = np.zeros(n + 1)
    c[-1] = 1.0
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.array([v[frozenset(players)]])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(None, None)] * (n + 1), method="highs")
    if not res.success:
        raise RuntimeError(f"least-core LP failed: {res.message}")
    alloc = {p: float(res.x[i]) for i, p in enumerate(players)}
    return float(res.x[-1]), alloc


def core_nonempty(players, v, tol=TOL) -> bool:
    eps, _ = least_core(players, v)
    return eps <= tol


def core_bounds(players, v):
    """Min and max payoff of each player over the core; None if the core is empty."""
    players = _check_game(players, v)
    n = len(players)
    A_ub, b_ub = _core_constraints(players, v)
    A_eq = np.ones((1, n))
    b_eq = np.array([v[frozenset(players)]])
    bounds = {}
    for i, p in enumerate(players):
        out = []
        for sign in (1.0, -1.0):
            c = np.zeros(n)
            c[i] = sign
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                          bounds=[(None, None)] * n, method="highs")
            if not res.success:
                return None
            out.append(float(sign * res.fun))
        bounds[p] = (out[0], out[1])
    return bounds


def in_core(allocation, players, v, tol=TOL) -> bool:
    """Efficiency and every coalition's constraint x(S) >= v(S) - tol."""
    players = _check_game(players, v)
    x = np.array([allocation[p] for p in players], dtype=float)
    if abs(x.sum() - v[frozenset(players)]) > tol:
        return False
    return all(x @ _indicator(players, s) >= v[s] - tol
               for s in _all_coalitions(players, include_grand=False))


def excess(allocation, players, v) -> dict[frozenset, float]:
    """Dissatisfaction e(S, x) = v(S) - x(S) for every proper coalition (<= 0 means in core)."""
    players = _check_game(players, v)
    x = np.array([allocation[p] for p in players], dtype=float)
    return {s: float(v[s] - x @ _indicator(players, s))
            for s in _all_coalitions(players, include_grand=False)}


def nucleolus(players, v, tol=1e-6, max_stages=None):
    """Nucleolus via the sequential-LP method (Schmeidler / Maschler-Peleg-Shapley).

    At each stage the maximum dissatisfaction v(S) - x(S) is minimised over the
    coalitions not yet fixed; coalitions whose dissatisfaction is forced to that
    maximum are then fixed. Stops once the fixed equations determine x uniquely.
    """
    players = _check_game(players, v)
    n = len(players)
    proper = list(_all_coalitions(players, include_grand=False))
    grand = frozenset(players)
    fixed: dict[frozenset, float] = {}
    max_stages = max_stages or len(proper) + 1

    def build_eq():
        rows = [np.ones(n)]
        rhs = [v[grand]]
        for s, e in fixed.items():
            rows.append(_indicator(players, s))
            rhs.append(v[s] - e)
        return np.array(rows), np.array(rhs)

    for _ in range(max_stages):
        A_eq, b_eq = build_eq()
        if np.linalg.matrix_rank(A_eq) == n:
            res = linprog(np.zeros(n), A_eq=A_eq, b_eq=b_eq,
                          bounds=[(None, None)] * n, method="highs")
            return {p: float(res.x[i]) for i, p in enumerate(players)}

        free = [s for s in proper if s not in fixed]
        # Variables: x (n) and t (max dissatisfaction over free coalitions).
        A_ub = np.array([np.append(-_indicator(players, s), -1.0) for s in free])
        b_ub = np.array([-v[s] for s in free])
        A_eq_t = np.hstack([A_eq, np.zeros((A_eq.shape[0], 1))])
        c = np.zeros(n + 1)
        c[-1] = 1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq_t, b_eq=b_eq,
                      bounds=[(None, None)] * (n + 1), method="highs")
        if not res.success:
            raise RuntimeError(f"nucleolus stage LP failed: {res.message}")
        t_star = res.fun

        newly = []
        t_bounds = [(None, None)] * n + [(None, t_star + 1e-9)]
        for s in free:
            # Maximise x(S) under the same constraints: the smallest possible
            # dissatisfaction of S is v(S) - max x(S). If that still reaches t_star,
            # S sits at t_star in every feasible allocation and is fixed.
            c_s = np.zeros(n + 1)
            c_s[:n] = -_indicator(players, s)
            res_s = linprog(c_s, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq_t, b_eq=b_eq,
                            bounds=t_bounds, method="highs")
            if res_s.success and v[s] + res_s.fun >= t_star - tol:
                newly.append(s)
        if not newly:
            raise RuntimeError("nucleolus: no coalition became fixed; cannot continue")
        for s in newly:
            fixed[s] = t_star

    raise RuntimeError("nucleolus did not converge within max_stages")
