"""Demo users (the brief's Option A: hardcoded users and roles).

One user per role, so the demo can show how the same question gives different answers
depending on who asks. Only password HASHES are stored here (see passwords.py); the demo
passwords are listed in the README so reviewers can sign in.

    user ID        password       role
    viewer.demo    Viewer#2026    viewer
    analyst.demo   Analyst#2026   analyst
    admin.demo     Admin#2026     administrator

In a real bank this module would be replaced by the bank's identity provider (e.g. Azure AD
over OpenID Connect); the rest of the app only needs a User with a role.
"""

from pydantic import BaseModel

from app.auth.passwords import hash_password, verify_password
from app.auth.rbac import Role


class User(BaseModel):
    user_id: str
    display_name: str
    role: Role
    department: str


class UserRecord(User):
    """A stored user. The password hash never leaves this module (User is what the app uses)."""

    password_hash: str

    def public(self) -> User:
        return User(**self.model_dump(exclude={"password_hash"}))


_RECORDS: dict[str, UserRecord] = {
    record.user_id: record
    for record in (
        UserRecord(
            user_id="viewer.demo",
            display_name="Vihanga (Branch Staff)",
            role=Role.VIEWER,
            department="retail_products",
            password_hash="scrypt$16384$8$1$7RHaNZfanHLRU/h4QLPvQQ==$L35BkjYUn2i9DFuk2poFzALQvLixR5JGOF+ZvyYIh1o=",
        ),
        UserRecord(
            user_id="analyst.demo",
            display_name="Anuki (Operations Analyst)",
            role=Role.ANALYST,
            department="it_ops",
            password_hash="scrypt$16384$8$1$EeFej9t9N2udioLzqqOceQ==$FormiaL+Tm80F7JZD8UdRwPOfFB7zug4yH3ldk2H65Y=",
        ),
        UserRecord(
            user_id="admin.demo",
            display_name="Ashan (Platform Administrator)",
            role=Role.ADMINISTRATOR,
            department="security",
            password_hash="scrypt$16384$8$1$HpnSkp+lexuCoRGXTRhMhw==$fwqLPMcN3sszQjkIo7/Eesj10x4h3jVpXFVw4UJFvhA=",
        ),
    )
}

DEMO_USERS: dict[str, User] = {user_id: record.public() for user_id, record in _RECORDS.items()}

# Checked when the user ID is unknown, so a wrong user ID takes as long as a wrong password.
# Otherwise response times would reveal which user IDs exist.
_DUMMY_HASH = hash_password("not-a-real-password")


def get_user(user_id: str) -> User | None:
    return DEMO_USERS.get(user_id)


def authenticate(user_id: str, password: str) -> User | None:
    """The user if the ID and password match, otherwise None (never says which one was wrong)."""
    record = _RECORDS.get(user_id)
    if record is None:
        verify_password(password, _DUMMY_HASH)
        return None
    return record.public() if verify_password(password, record.password_hash) else None
