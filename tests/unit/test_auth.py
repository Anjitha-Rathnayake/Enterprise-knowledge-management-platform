"""Tests for sign-in, login tokens, role checks on endpoints and tool permissions."""

from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import SecretStr, ValidationError

from app.agents.state import AgentContext
from app.auth.passwords import hash_password, verify_password
from app.auth.rbac import Role
from app.auth.security import create_access_token, user_from_token
from app.auth.users import authenticate, get_user
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.tools import registry
from app.tools.registry import allowed_tools, authorize_tool_call, can_use_tool
from tests.conftest import TEST_JWT_SECRET, auth_headers, make_settings

# --- Passwords ---


def test_password_hash_verifies_only_the_right_password():
    stored = hash_password("Correct#Horse1")

    assert verify_password("Correct#Horse1", stored)
    assert not verify_password("correct#horse1", stored)
    assert "Correct#Horse1" not in stored


def test_same_password_gets_a_different_hash_each_time():
    assert hash_password("same") != hash_password("same")  # random salt


@pytest.mark.parametrize("stored", ["", "plain-text-password", "md5$abc", "scrypt$x$y$z$not$base64"])
def test_malformed_stored_hash_never_matches(stored):
    assert not verify_password("anything", stored)


def test_demo_users_can_authenticate():
    assert authenticate("analyst.demo", "Analyst#2026").role == Role.ANALYST
    assert authenticate("analyst.demo", "wrong") is None
    assert authenticate("nobody", "Analyst#2026") is None


# --- Login endpoint ---


async def test_login_returns_a_token_that_works(client):
    response = await client.post("/auth/login", json={"username": "admin.demo", "password": "Admin#2026"})

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 3600
    assert body["user"]["role"] == "administrator"

    me = await client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.json()["user_id"] == "admin.demo"


@pytest.mark.parametrize(
    "credentials",
    [{"username": "admin.demo", "password": "wrong"}, {"username": "no.such.user", "password": "Admin#2026"}],
)
async def test_failed_login_does_not_say_which_part_was_wrong(client, credentials):
    response = await client.post("/auth/login", json=credentials)

    assert response.status_code == 401
    assert response.json()["error"]["message"] == "Wrong user ID or password."


async def test_login_attempts_are_rate_limited(client, use_settings):
    use_settings(login_rate_limit_capacity=3, login_rate_limit_refill_per_second=0.01)
    wrong = {"username": "admin.demo", "password": "guess"}

    statuses = [(await client.post("/auth/login", json=wrong)).status_code for _ in range(4)]

    assert statuses == [401, 401, 401, 429]


async def test_login_rejects_oversized_password(client):
    response = await client.post("/auth/login", json={"username": "admin.demo", "password": "x" * 129})

    assert response.status_code == 422


async def test_me_lists_access_levels_and_tools(client):
    response = await client.get("/auth/me", headers=auth_headers("viewer.demo"))

    body = response.json()
    assert body["access_levels"] == ["internal"]
    assert body["allowed_tools"] == ["document_research", "knowledge_search", "service_status"]


# --- Tokens ---


def test_token_round_trip():
    settings = make_settings()
    token, lifetime = create_access_token(get_user("viewer.demo"), settings)

    assert user_from_token(token, settings).user_id == "viewer.demo"
    assert lifetime == settings.jwt_expire_minutes * 60


def test_expired_token_is_rejected():
    settings = make_settings()
    token, _ = create_access_token(get_user("viewer.demo"), settings, now=datetime.now(UTC) - timedelta(hours=2))

    with pytest.raises(AuthenticationError, match="expired"):
        user_from_token(token, settings)


def test_token_signed_with_another_secret_is_rejected():
    forged, _ = create_access_token(get_user("viewer.demo"), make_settings(jwt_secret=SecretStr("another-secret-" * 3)))

    with pytest.raises(AuthenticationError):
        user_from_token(forged, make_settings())


def test_changing_the_role_in_a_token_breaks_it():
    """A viewer edits their token to say "administrator": the signature no longer matches."""
    settings = make_settings()
    token, _ = create_access_token(get_user("viewer.demo"), settings)
    header, payload, signature = token.split(".")
    claims = jwt.decode(token, options={"verify_signature": False})
    tampered_payload = jwt.encode(claims | {"role": "administrator"}, "x" * 32, algorithm="HS256").split(".")[1]

    with pytest.raises(AuthenticationError):
        user_from_token(f"{header}.{tampered_payload}.{signature}", settings)


def test_unsigned_token_is_rejected():
    claims = {"sub": "admin.demo", "iss": make_settings().jwt_issuer, "iat": datetime.now(UTC), "exp": datetime.now(UTC) + timedelta(hours=1)}
    unsigned = jwt.encode(claims, key=None, algorithm="none")

    with pytest.raises(AuthenticationError):
        user_from_token(unsigned, make_settings())


def test_role_is_taken_from_the_server_not_the_token():
    """A token claiming a higher role still gives the user's real role."""
    settings = make_settings()
    claims = {
        "sub": "viewer.demo", "role": "administrator", "iss": settings.jwt_issuer,
        "iat": datetime.now(UTC), "exp": datetime.now(UTC) + timedelta(hours=1),
    }
    token = jwt.encode(claims, TEST_JWT_SECRET.get_secret_value(), algorithm="HS256")

    assert user_from_token(token, settings).role == Role.VIEWER


async def test_garbage_bearer_token_gets_401(client):
    response = await client.get("/auth/me", headers={"Authorization": "Bearer not.a.token"})

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_production_refuses_a_weak_jwt_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make_settings(app_env="production", jwt_secret=SecretStr("change-me"))
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        make_settings(app_env="production", jwt_secret=SecretStr("short"))
    assert make_settings(app_env="production", jwt_secret=SecretStr("y" * 40)).app_env == "production"


# --- Admin endpoints ---


@pytest.mark.parametrize("user_id", ["viewer.demo", "analyst.demo"])
async def test_admin_endpoints_refuse_other_roles(client, user_id):
    response = await client.get("/admin/permissions", headers=auth_headers(user_id))

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "NOT_AUTHORIZED"


async def test_admin_sees_the_permission_tables(client):
    response = await client.get("/admin/permissions", headers=auth_headers("admin.demo"))

    roles = {row["role"]: row for row in response.json()["roles"]}
    assert roles["viewer"]["access_levels"] == ["internal"]
    assert roles["administrator"]["access_levels"] == ["internal", "confidential", "restricted"]
    assert "python_analysis" not in roles["viewer"]["tools"]

    users = await client.get("/admin/users", headers=auth_headers("admin.demo"))
    assert {u["user_id"] for u in users.json()} == {"viewer.demo", "analyst.demo", "admin.demo"}
    assert "password_hash" not in users.text


# --- Tool permissions ---


def test_tools_are_denied_by_default():
    assert not can_use_tool(Role.ADMINISTRATOR, "delete_everything")


def test_tool_permissions_by_role():
    assert allowed_tools(Role.VIEWER) == ["document_research", "knowledge_search", "service_status"]
    assert "python_analysis" in allowed_tools(Role.ANALYST)


def test_tool_refuses_a_role_without_permission(monkeypatch):
    context = AgentContext(user_id="v1", role=Role.VIEWER, session_id="s1")
    monkeypatch.setattr(registry, "get_runtime", lambda _: type("Runtime", (), {"context": context})())

    assert authorize_tool_call("knowledge_search") is context
    with pytest.raises(AuthorizationError, match="viewer"):
        authorize_tool_call("python_analysis")


def test_tool_refuses_without_a_signed_in_user():
    with pytest.raises(AuthorizationError):
        authorize_tool_call("knowledge_search")  # called outside a graph run: no user
