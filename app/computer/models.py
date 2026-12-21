from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional


@dataclass(slots=True)
class ComputerControlError:
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(slots=True)
class ComputerControlResult:
    success: bool
    operation: str
    data: Any = None
    error: Optional[ComputerControlError] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "operation": self.operation,
            "data": self.data,
            "error": self.error.to_dict() if self.error else None,
        }


@dataclass(frozen=True, slots=True)
class ScreenDimensions:
    width: int
    height: int


@dataclass(slots=True)
class ApplicationWindow:
    window_id: str
    title: str
    application: str
    focused: bool = False
    minimized: bool = False
    maximized: bool = False
    process_id: Optional[int] = None
    window_class: str = ""
    visible: bool = True
    window_owner_process_id: Optional[int] = None
    application_process_id: Optional[int] = None
    is_window_valid: bool = True


@dataclass(frozen=True, slots=True)
class Screenshot:
    width: int
    height: int
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    image_data: Optional[bytes] = field(default=None, repr=False)
    is_mock: bool = True
