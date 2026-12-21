from __future__ import annotations

import json
from typing import Any

from app.computer.application_launch import ApplicationRegistry
from app.computer.windows import WindowsComputerControlProvider
from app.config.settings import Settings


def run_application_check(settings: Settings, application_name: str) -> int:
    try:
        registry = ApplicationRegistry.from_settings(settings)
    except (TypeError, ValueError):
        print(json.dumps({"success": False, "error": "invalid_application_allowlist"}))
        return 2
    application = registry.get(application_name)
    if application is not None:
        status = "resolved" if application.enabled else "disabled"
    else:
        application, status = registry.resolve(application_name)
    if status != "resolved" or application is None:
        print(
            json.dumps(
                {
                    "success": False,
                    "error": (
                        "application_disabled" if status == "disabled" else "unknown_application"
                    ),
                    "recognized_application": (
                        application.application_id if application is not None else None
                    ),
                    "authorization_result": "denied",
                }
            )
        )
        return 2

    provider = WindowsComputerControlProvider(settings=settings)
    result: dict[str, Any] = provider.diagnose_authorized_application(
        application.application_id
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("success") is True else 1
