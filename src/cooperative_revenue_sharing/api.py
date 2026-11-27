"""FastAPI service: Shapley values for a submitted characteristic function."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator, model_validator

from .solutions import shapley_values

MAX_PLAYERS = 10


class CoalitionValue(BaseModel):
    coalition: list[str] = Field(min_length=1, description="Player names in the coalition")
    value: float = Field(allow_inf_nan=False, description="Characteristic value v(S)")


class ShapleyRequest(BaseModel):
    players: list[str] = Field(min_length=2, max_length=MAX_PLAYERS)
    characteristic_function: list[CoalitionValue] = Field(min_length=1)

    @field_validator("players")
    @classmethod
    def players_unique_and_nonempty(cls, players: list[str]) -> list[str]:
        if any(not p.strip() for p in players):
            raise ValueError("player names must be nonempty")
        if len(set(players)) != len(players):
            raise ValueError("player names must be unique")
        return players

    @model_validator(mode="after")
    def check_coalitions(self) -> "ShapleyRequest":
        players = set(self.players)
        seen: set[frozenset[str]] = set()
        for item in self.characteristic_function:
            members = item.coalition
            if len(set(members)) != len(members):
                raise ValueError(f"coalition {members} repeats a player")
            unknown = [m for m in members if m not in players]
            if unknown:
                raise ValueError(f"coalition {members} has unknown players {unknown}")
            key = frozenset(members)
            if key in seen:
                raise ValueError(f"coalition {members} is given more than once")
            seen.add(key)
        expected = 2 ** len(self.players) - 1
        if len(seen) != expected:
            raise ValueError(
                f"characteristic function must give all {expected} nonempty coalitions, "
                f"got {len(seen)}"
            )
        return self


class ShapleyResponse(BaseModel):
    shapley: dict[str, float]
    grand_coalition_value: float
    efficiency_gap: float


app = FastAPI(
    title="Cooperative revenue sharing",
    description="Shapley values for a simulated consortium game (assumed parameters).",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/shapley", response_model=ShapleyResponse)
def shapley(request: ShapleyRequest) -> ShapleyResponse:
    v = {frozenset(item.coalition): item.value for item in request.characteristic_function}
    phi = shapley_values(request.players, v)
    grand = v[frozenset(request.players)]
    return ShapleyResponse(
        shapley={p: float(phi[p]) for p in request.players},
        grand_coalition_value=float(grand),
        efficiency_gap=float(sum(phi.values()) - grand),
    )
