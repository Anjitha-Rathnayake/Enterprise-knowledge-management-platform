"""Administrator-only endpoints.

GET /admin/users         every user and their role
GET /admin/permissions   what each role may see (document access levels) and use (tools)

Viewers and analysts get 403. These endpoints make the access rules visible, which helps
reviews and audits: the answer comes from the same tables the app enforces.
"""

from fastapi import APIRouter

from app.api.dependencies import AdminUser, SettingsDep
from app.api.routes.auth import user_out
from app.api.schemas import PermissionsOut, RolePermissions, UserOut
from app.auth.rbac import Role, allowed_access_levels
from app.auth.users import DEMO_USERS
from app.tools.registry import allowed_tools

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/users", response_model=list[UserOut], summary="List users (administrators only)")
async def list_users(admin: AdminUser) -> list[UserOut]:
    return [user_out(user) for user in DEMO_USERS.values()]


@router.get("/permissions", response_model=PermissionsOut, summary="Role permissions (administrators only)")
async def permissions(admin: AdminUser, settings: SettingsDep) -> PermissionsOut:
    return PermissionsOut(
        roles=[
            RolePermissions(
                role=role.value,
                access_levels=[level.value for level in allowed_access_levels(role)],
                tools=allowed_tools(role),
            )
            for role in Role
        ],
        rate_limit={
            "chat_capacity": settings.rate_limit_capacity,
            "chat_refill_per_second": settings.rate_limit_refill_per_second,
            "login_capacity": settings.login_rate_limit_capacity,
            "login_refill_per_second": settings.login_rate_limit_refill_per_second,
        },
    )
