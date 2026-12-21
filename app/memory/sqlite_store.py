from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.memory.base import MemoryRecord, MemoryScope, MemoryStore, MemoryType


class SQLiteMemoryStore(MemoryStore):
    """SQLite-backed persistent memory store with schema initialization and transactions."""

    def __init__(self, database_url: str = "memory.db") -> None:
        self.database_url = database_url
        database_path = Path(database_url.replace("sqlite:///", "").replace("sqlite://", ""))
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connect = sqlite3.connect(database_path)
        self._connect.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        self._connect.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                memory_id TEXT PRIMARY KEY,
                memory_type TEXT NOT NULL,
                content TEXT NOT NULL,
                normalized_content TEXT NOT NULL,
                source TEXT NOT NULL,
                confidence TEXT NOT NULL,
                importance TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT,
                access_count INTEGER NOT NULL DEFAULT 0,
                expiration_at TEXT,
                conversation_id TEXT,
                tags TEXT,
                metadata TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                scope TEXT NOT NULL DEFAULT 'USER',
                qualifier TEXT,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                version INTEGER NOT NULL DEFAULT 1,
                superseded_by TEXT,
                valid_from TEXT,
                valid_until TEXT
            )
            """
        )
        self._migrate_schema()
        self._connect.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_tags (
                memory_id TEXT NOT NULL,
                tag TEXT NOT NULL,
                PRIMARY KEY (memory_id, tag)
            )
            """
        )
        self._connect.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_metadata (
                memory_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                PRIMARY KEY (memory_id, key)
            )
            """
        )
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_memory_type ON memories(memory_type)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_updated_at ON memories(updated_at)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_last_accessed_at ON memories(last_accessed_at)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(active)")
        self._connect.execute("CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope)")
        self._connect.commit()

    def _migrate_schema(self) -> None:
        columns = [row[1] for row in self._connect.execute("PRAGMA table_info(memories)").fetchall()]
        for column_name, column_sql in {
            "qualifier": "ALTER TABLE memories ADD COLUMN qualifier TEXT",
            "status": "ALTER TABLE memories ADD COLUMN status TEXT NOT NULL DEFAULT 'ACTIVE'",
            "version": "ALTER TABLE memories ADD COLUMN version INTEGER NOT NULL DEFAULT 1",
            "superseded_by": "ALTER TABLE memories ADD COLUMN superseded_by TEXT",
            "valid_from": "ALTER TABLE memories ADD COLUMN valid_from TEXT",
            "valid_until": "ALTER TABLE memories ADD COLUMN valid_until TEXT",
        }.items():
            if column_name not in columns:
                try:
                    self._connect.execute(column_sql)
                except sqlite3.DatabaseError:
                    pass
        self._connect.commit()

    def insert(self, record: MemoryRecord) -> MemoryRecord:
        self._connect.execute(
            """
            INSERT INTO memories (
                memory_id, memory_type, content, normalized_content, source, confidence, importance,
                created_at, updated_at, last_accessed_at, access_count, expiration_at,
                conversation_id, tags, metadata, active, scope, qualifier, status, version, superseded_by, valid_from, valid_until
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.memory_id,
                record.memory_type.value,
                record.content,
                record.normalized_content,
                record.source.value,
                record.confidence.value,
                record.importance.value,
                record.created_at.isoformat(),
                record.updated_at.isoformat(),
                record.last_accessed_at.isoformat() if record.last_accessed_at else None,
                record.access_count,
                record.expiration_at.isoformat() if record.expiration_at else None,
                record.conversation_id,
                json.dumps(record.tags),
                json.dumps(record.metadata),
                int(record.active),
                record.scope.value,
                record.qualifier,
                record.status.value,
                record.version,
                record.superseded_by,
                record.valid_from.isoformat() if record.valid_from else None,
                record.valid_until.isoformat() if record.valid_until else None,
            ),
        )
        for tag in record.tags:
            self._connect.execute("INSERT OR REPLACE INTO memory_tags (memory_id, tag) VALUES (?, ?)", (record.memory_id, tag))
        for key, value in record.metadata.items():
            self._connect.execute("INSERT OR REPLACE INTO memory_metadata (memory_id, key, value) VALUES (?, ?, ?)", (record.memory_id, key, str(value)))
        self._connect.commit()
        return record

    def get(self, memory_id: str) -> Optional[MemoryRecord]:
        row = self._connect.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def update(self, memory_id: str, changes: Dict[str, Any]) -> Optional[MemoryRecord]:
        if not changes:
            return self.get(memory_id)
        record = self.get(memory_id)
        if record is None:
            return None
        for key, value in changes.items():
            if key in {"memory_id", "created_at", "memory_type", "source", "confidence", "importance", "scope"}:
                continue
            setattr(record, key, value)
        record.updated_at = datetime.now(timezone.utc)
        self._connect.execute(
            """
            UPDATE memories SET
                content = ?, normalized_content = ?, updated_at = ?, last_accessed_at = ?, access_count = ?, expiration_at = ?,
                conversation_id = ?, tags = ?, metadata = ?, active = ?, scope = ?, qualifier = ?, status = ?, version = ?, superseded_by = ?, valid_from = ?, valid_until = ?
            WHERE memory_id = ?
            """,
            (
                record.content,
                record.normalized_content,
                record.updated_at.isoformat(),
                record.last_accessed_at.isoformat() if record.last_accessed_at else None,
                record.access_count,
                record.expiration_at.isoformat() if record.expiration_at else None,
                record.conversation_id,
                json.dumps(record.tags),
                json.dumps(record.metadata),
                int(record.active),
                record.scope.value,
                record.qualifier,
                record.status.value,
                record.version,
                record.superseded_by,
                record.valid_from.isoformat() if record.valid_from else None,
                record.valid_until.isoformat() if record.valid_until else None,
                memory_id,
            ),
        )
        self._connect.commit()
        return self.get(memory_id)

    def delete(self, memory_id: str) -> bool:
        cursor = self._connect.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
        self._connect.commit()
        return cursor.rowcount > 0

    def clear(self, scope: Optional[MemoryScope] = None) -> int:
        if scope is None:
            cursor = self._connect.execute("DELETE FROM memories")
        else:
            cursor = self._connect.execute("DELETE FROM memories WHERE scope = ?", (scope.value,))
        self._connect.commit()
        return cursor.rowcount

    def search(self, query: str, *, limit: int = 10, scope: Optional[MemoryScope] = None) -> List[MemoryRecord]:
        if not query:
            return []
        normalized = query.strip().lower()
        clauses: List[str] = []
        params: List[Any] = []
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope.value)
        clauses.append("(normalized_content LIKE ? OR content LIKE ?)")
        params.extend([f"%{normalized}%", f"%{query}%"])
        clauses.append("active = 1")
        sql = "SELECT * FROM memories WHERE " + " AND ".join(clauses) + " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        rows = self._connect.execute(sql, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count(self, *, active_only: bool = True) -> int:
        sql = "SELECT COUNT(*) FROM memories WHERE active = 1" if active_only else "SELECT COUNT(*) FROM memories"
        row = self._connect.execute(sql).fetchone()
        return int(row[0])

    def list_recent(self, *, limit: int = 10) -> List[MemoryRecord]:
        rows = self._connect.execute("SELECT * FROM memories WHERE active = 1 ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_by_type(self, memory_type: MemoryType, *, limit: int = 10) -> List[MemoryRecord]:
        rows = self._connect.execute("SELECT * FROM memories WHERE memory_type = ? AND active = 1 ORDER BY updated_at DESC LIMIT ?", (memory_type.value, limit)).fetchall()
        return [self._row_to_record(row) for row in rows]

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        tags = json.loads(row["tags"]) if row["tags"] else []
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        keys = set(row.keys())
        qualifier = row["qualifier"] if "qualifier" in keys else None
        status = row["status"] if "status" in keys else "ACTIVE"
        version = int(row["version"]) if "version" in keys else 1
        superseded_by = row["superseded_by"] if "superseded_by" in keys else None
        valid_from = datetime.fromisoformat(row["valid_from"]) if "valid_from" in keys and row["valid_from"] else None
        valid_until = datetime.fromisoformat(row["valid_until"]) if "valid_until" in keys and row["valid_until"] else None
        return MemoryRecord(
            memory_id=row["memory_id"],
            memory_type=row["memory_type"],
            content=row["content"],
            normalized_content=row["normalized_content"],
            source=row["source"],
            confidence=row["confidence"],
            importance=row["importance"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_accessed_at=datetime.fromisoformat(row["last_accessed_at"]) if row["last_accessed_at"] else None,
            access_count=int(row["access_count"]),
            expiration_at=datetime.fromisoformat(row["expiration_at"]) if row["expiration_at"] else None,
            conversation_id=row["conversation_id"],
            tags=tags,
            metadata=metadata,
            active=bool(row["active"]),
            scope=row["scope"],
            qualifier=qualifier,
            status=status,
            version=version,
            superseded_by=superseded_by,
            valid_from=valid_from,
            valid_until=valid_until,
        )

    def close(self) -> None:
        self._connect.close()

    def __enter__(self) -> "SQLiteMemoryStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
