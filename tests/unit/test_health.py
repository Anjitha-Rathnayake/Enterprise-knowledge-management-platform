"""Tests for the liveness and readiness endpoints."""

from tests.conftest import ALL_KEYS


async def test_liveness_returns_ok(client):
    response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"


async def test_readiness_is_degraded_when_keys_are_missing(client):
    response = await client.get("/health/ready")

    assert response.status_code == 200  # degraded, not down
    body = response.json()
    assert body["status"] == "degraded"
    assert set(body["missing_configuration"]) == {"LLM_API_KEY", "PINECONE_API_KEY", "LANGSMITH_API_KEY"}


async def test_readiness_is_ready_when_all_keys_are_set_and_agents_built(app, client, use_settings):
    use_settings(**ALL_KEYS)
    app.state.agent_graph = object()  # stands in for the graph built at startup
    app.state.memory_persistent = True

    response = await client.get("/health/ready")

    body = response.json()
    assert body["status"] == "ready"
    assert all(body["checks"].values())
    assert body["missing_configuration"] == []
