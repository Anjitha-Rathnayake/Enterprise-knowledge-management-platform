"""Demo users (the brief's Option A: hardcoded users and roles).

One user per role, so the demo can show how the same question gives different answers
depending on who asks. Passwords and login tokens are added in the authentication step.
"""

from pydantic import BaseModel

from app.auth.rbac import Role


class User(BaseModel):
    user_id: str
    display_name: str
    role: Role
    department: str


DEMO_USERS: dict[str, User] = {
    user.user_id: user
    for user in (
        User(user_id="viewer.demo", display_name="Vihanga (Branch Staff)", role=Role.VIEWER, department="retail_products"),
        User(user_id="analyst.demo", display_name="Anuki (Operations Analyst)", role=Role.ANALYST, department="it_ops"),
        User(user_id="admin.demo", display_name="Ashan (Platform Administrator)", role=Role.ADMINISTRATOR, department="security"),
    )
}


def get_user(user_id: str) -> User | None:
    return DEMO_USERS.get(user_id)
