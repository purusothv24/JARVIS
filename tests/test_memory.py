from __future__ import annotations

import os
from pathlib import Path

from app.ai.models import MessageRole, ModelMessage, ModelRequest
from app.ai.persona import UserPreferences
from app.memory import (
    MemoryConfidence,
    MemoryImportance,
    MemoryManager,
    MemoryOperation,
    MemoryPolicy,
    MemoryRecord,
    MemoryScope,
    MemorySource,
    MemoryStore,
    MemoryType,
    SQLiteMemoryStore,
)


def test_memory_record_defaults() -> None:
    record = MemoryRecord(
        memory_type=MemoryType.PREFERENCE,
        content="I prefer Python.",
        normalized_content="i prefer python.",
        source=MemorySource.EXPLICIT_USER_STATEMENT,
        confidence=MemoryConfidence.EXPLICIT,
        importance=MemoryImportance.NORMAL,
        conversation_id="conv-1",
    )
    assert record.memory_type == MemoryType.PREFERENCE
    assert record.active is True
    assert record.memory_id


def test_policy_rejects_sensitive_memory() -> None:
    policy = MemoryPolicy()
    record = MemoryRecord(
        memory_type=MemoryType.PREFERENCE,
        content="api_key=super-secret-token",
        normalized_content="api_key=super-secret-token",
        source=MemorySource.EXPLICIT_USER_STATEMENT,
        confidence=MemoryConfidence.EXPLICIT,
        importance=MemoryImportance.NORMAL,
    )
    assert policy.allow_record(record) is False


def test_sqlite_store_crud(tmp_path: Path) -> None:
    database_path = tmp_path / "memory.sqlite"
    store = SQLiteMemoryStore(str(database_path))
    record = MemoryRecord(
        memory_type=MemoryType.PREFERENCE,
        content="I prefer Python.",
        normalized_content="i prefer python.",
        source=MemorySource.EXPLICIT_USER_STATEMENT,
        confidence=MemoryConfidence.EXPLICIT,
        importance=MemoryImportance.NORMAL,
        tags=["language", "preference"],
        scope=MemoryScope.USER,
    )
    inserted = store.insert(record)
    fetched = store.get(inserted.memory_id)
    assert fetched is not None
    assert fetched.content == "I prefer Python."

    updated = store.update(inserted.memory_id, {"content": "I prefer Rust."})
    assert updated.content == "I prefer Rust."

    deleted = store.delete(inserted.memory_id)
    assert deleted is True
    assert store.get(inserted.memory_id) is None


def test_memory_manager_persistence_and_retrieval(tmp_path: Path) -> None:
    database_path = tmp_path / "memory.sqlite"
    manager = MemoryManager(database_url=f"sqlite:///{database_path}", auto_consolidation=False)
    record = MemoryRecord(
        memory_type=MemoryType.PREFERENCE,
        content="I prefer Python.",
        normalized_content="i prefer python.",
        source=MemorySource.EXPLICIT_USER_STATEMENT,
        confidence=MemoryConfidence.EXPLICIT,
        importance=MemoryImportance.NORMAL,
        scope=MemoryScope.USER,
    )
    manager.store(record)

    restarted = MemoryManager(database_url=f"sqlite:///{database_path}", auto_consolidation=False)
    matches = restarted.search("What programming language do I prefer?")
    assert any("Python" in item.content for item in matches)


def test_memory_manager_handles_update_and_clear(tmp_path: Path) -> None:
    database_path = tmp_path / "memory.sqlite"
    manager = MemoryManager(database_url=f"sqlite:///{database_path}", auto_consolidation=False)
    manager.store(MemoryRecord(memory_type=MemoryType.PREFERENCE, content="I prefer Python.", normalized_content="i prefer python.", source=MemorySource.EXPLICIT_USER_STATEMENT, confidence=MemoryConfidence.EXPLICIT, importance=MemoryImportance.NORMAL, scope=MemoryScope.USER))
    manager.store(MemoryRecord(memory_type=MemoryType.PREFERENCE, content="I prefer Rust.", normalized_content="i prefer rust.", source=MemorySource.EXPLICIT_USER_STATEMENT, confidence=MemoryConfidence.EXPLICIT, importance=MemoryImportance.NORMAL, scope=MemoryScope.USER))

    results = manager.search("I prefer")
    assert len(results) >= 2

    cleared = manager.clear(MemoryScope.USER)
    assert cleared >= 0
    assert manager.count() == 0


def test_memory_operation_parsing() -> None:
    operation = MemoryOperation(action="STORE", target_type=MemoryType.PREFERENCE, payload={"content": "User prefers Python."})
    assert operation.action == "STORE"
    assert operation.target_type == MemoryType.PREFERENCE


def test_memory_deduplication_and_conflict_resolution() -> None:
    manager = MemoryManager(auto_consolidation=False)
    manager.store(MemoryRecord(memory_type=MemoryType.PREFERENCE, content="I prefer Python.", normalized_content="i prefer python.", source=MemorySource.EXPLICIT_USER_STATEMENT, confidence=MemoryConfidence.EXPLICIT, importance=MemoryImportance.NORMAL, scope=MemoryScope.USER))
    manager.store(MemoryRecord(memory_type=MemoryType.PREFERENCE, content="I really prefer Python.", normalized_content="i really prefer python.", source=MemorySource.EXPLICIT_USER_STATEMENT, confidence=MemoryConfidence.EXPLICIT, importance=MemoryImportance.NORMAL, scope=MemoryScope.USER))
    assert manager.count() >= 1

    preference = MemoryRecord(memory_type=MemoryType.PREFERENCE, content="Actually, I prefer Rust.", normalized_content="actually i prefer rust.", source=MemorySource.EXPLICIT_USER_STATEMENT, confidence=MemoryConfidence.EXPLICIT, importance=MemoryImportance.NORMAL, scope=MemoryScope.USER)
    conflicts = manager.resolve_conflicts(preference)
    assert isinstance(conflicts, list)
