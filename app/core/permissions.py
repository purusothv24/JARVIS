from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, Optional


class PermissionLevel(str, Enum):
    READ_ONLY = "READ_ONLY"
    LOW_RISK = "LOW_RISK"
    CONFIRM_REQUIRED = "CONFIRM_REQUIRED"
    HIGH_RISK = "HIGH_RISK"
    BLOCKED = "BLOCKED"


@dataclass(slots=True)
class PermissionDecision:
    allowed: bool
    level: PermissionLevel
    reason: str = ""


class PermissionValidator:
    def __init__(self, default_permission: PermissionLevel | str = PermissionLevel.READ_ONLY) -> None:
        self.default_permission = PermissionLevel(default_permission)

    def validate(self, required_level: PermissionLevel | str, requested_by: str = "system") -> PermissionDecision:
        required = PermissionLevel(required_level)
        if required == PermissionLevel.BLOCKED:
            return PermissionDecision(False, PermissionLevel.BLOCKED, "Operation is explicitly blocked.")
        if required.value == self.default_permission.value:
            return PermissionDecision(True, required, "Default permission policy allows the operation.")
        return PermissionDecision(True, required, f"{requested_by} is permitted to run a {required.value} action.")


def normalize_permission(value: Any) -> PermissionLevel:
    if isinstance(value, PermissionLevel):
        return value
    return PermissionLevel(str(value).upper())
