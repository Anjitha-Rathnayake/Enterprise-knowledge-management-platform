"""Roles and what each role is allowed to see.

This module is the single source of truth for permissions. Retrieval uses it to decide which
document access levels a user may search; later steps add which tools each role may call.

Role -> document access levels:
    viewer         internal
    analyst        internal, confidential
    administrator  internal, confidential, restricted
"""

from enum import StrEnum


class Role(StrEnum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMINISTRATOR = "administrator"


class AccessLevel(StrEnum):
    """Sensitivity label on every document, from least to most sensitive."""

    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


ACCESS_LEVELS_BY_ROLE: dict[Role, tuple[AccessLevel, ...]] = {
    Role.VIEWER: (AccessLevel.INTERNAL,),
    Role.ANALYST: (AccessLevel.INTERNAL, AccessLevel.CONFIDENTIAL),
    Role.ADMINISTRATOR: (AccessLevel.INTERNAL, AccessLevel.CONFIDENTIAL, AccessLevel.RESTRICTED),
}


def allowed_access_levels(role: Role) -> tuple[AccessLevel, ...]:
    """Document access levels this role may read. Unknown roles get nothing (deny by default)."""
    return ACCESS_LEVELS_BY_ROLE.get(role, ())
