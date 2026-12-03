"""Sign-in for the hardcoded demo users.

POST /auth/login   user ID + password -> a login token (JWT), valid JWT_EXPIRE_MINUTES
GET  /auth/me      who the token belongs to, their role and what they may see and use

Clients send the token on every other request: "Authorization: Bearer <token>".
There is no logout endpoint: tokens are not stored on the server, so signing out means the
client forgets its token, and it stops working when it expires.
"""

from fastapi import APIRouter, Depends

from app.api.dependencies import CurrentUser, SettingsDep, login_rate_limit
from app.api.schemas import LoginRequest, TokenResponse, UserOut
from app.auth.rbac import allowed_access_levels
from app.auth.security import create_access_token
from app.auth.users import User, authenticate
from app.core.exceptions import AuthenticationError
from app.core.logging import get_logger
from app.tools.registry import allowed_tools

log = get_logger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


def user_out(user: User) -> UserOut:
    return UserOut(
        user_id=user.user_id,
        display_name=user.display_name,
        role=user.role.value,
        department=user.department,
        access_levels=[level.value for level in allowed_access_levels(user.role)],
        allowed_tools=allowed_tools(user.role),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Sign in",
    dependencies=[Depends(login_rate_limit)],
)
async def login(body: LoginRequest, settings: SettingsDep) -> TokenResponse:
    user = authenticate(body.username, body.password)
    if user is None:
        # One message for "unknown user" and "wrong password": it must not reveal which user IDs exist.
        log.warning("login_failed", username=body.username[:64])
        raise AuthenticationError("Wrong user ID or password.")
    token, expires_in = create_access_token(user, settings)
    log.info("login_succeeded", user_id=user.user_id, role=user.role.value)
    return TokenResponse(access_token=token, expires_in=expires_in, user=user_out(user))


@router.get("/me", response_model=UserOut, summary="Who am I")
async def me(user: CurrentUser) -> UserOut:
    return user_out(user)

