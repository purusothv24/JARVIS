from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
from typing import Generator

_TASK_EXECUTOR_INVOCATION: ContextVar[bool] = ContextVar("task_executor_invocation", default=False)
_TASK_EXECUTOR_CANCEL_EVENT: ContextVar[Event | None] = ContextVar(
    "task_executor_cancel_event",
    default=None,
)


@contextmanager
def _task_executor_invocation(
    cancel_event: Event | None = None,
) -> Generator[None, None, None]:
    invocation_token = _TASK_EXECUTOR_INVOCATION.set(True)
    cancellation_token = _TASK_EXECUTOR_CANCEL_EVENT.set(cancel_event)
    try:
        yield
    finally:
        _TASK_EXECUTOR_CANCEL_EVENT.reset(cancellation_token)
        _TASK_EXECUTOR_INVOCATION.reset(invocation_token)


def is_task_executor_invocation() -> bool:
    return _TASK_EXECUTOR_INVOCATION.get()


def is_task_executor_cancelled() -> bool:
    cancel_event = _TASK_EXECUTOR_CANCEL_EVENT.get()
    return cancel_event is not None and cancel_event.is_set()
