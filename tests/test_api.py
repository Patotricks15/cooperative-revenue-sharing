from fastapi.testclient import TestClient

from cooperative_revenue_sharing.api import app
from cooperative_revenue_sharing.game import default_game

client = TestClient(app)


def _payload(game):
    v = game.characteristic_function()
    return {
        "players": list(game.players),
        "characteristic_function": [
            {"coalition": sorted(s), "value": val} for s, val in v.items()
        ],
    }


def test_health_endpoint_reports_ok():
    assert client.get("/health").json() == {"status": "ok"}


def test_shapley_endpoint_returns_efficient_allocation():
    game = default_game()
    response = client.post("/shapley", json=_payload(game))
    assert response.status_code == 200
    body = response.json()
    assert abs(sum(body["shapley"].values()) - body["grand_coalition_value"]) < 1e-6
    assert abs(body["efficiency_gap"]) < 1e-6


def test_shapley_endpoint_rejects_malformed_input_with_422():
    game = default_game()
    bad = _payload(game)
    bad["characteristic_function"] = bad["characteristic_function"][:-1]  # missing a coalition
    assert client.post("/shapley", json=bad).status_code == 422
    assert client.post("/shapley", json={"players": ["a"]}).status_code == 422
