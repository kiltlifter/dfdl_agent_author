"""Zero-dependency SQLite checkpointer for durable LangGraph pause/resume across restarts.

Stores LangGraph checkpoints, channel blobs, and pending writes in
``<build_dir>/.checkpoints.sqlite`` using Python's built-in ``sqlite3`` module and
LangGraph's own ``serde`` serializer, so paused HITL runs survive process exits or
container restarts without requiring external database drivers.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
import sqlite3
import threading
from types import TracebackType
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """Persistent SQLite-backed LangGraph checkpointer using Python stdlib ``sqlite3``."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );

                CREATE TABLE IF NOT EXISTS run_threads (
                    thread_id TEXT PRIMARY KEY,
                    updated_at INTEGER NOT NULL
                );
                """
            )

    def __enter__(self) -> SqliteCheckpointSaver:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_latest_thread_id(self) -> str | None:
        """Return the most recently checkpointed ``thread_id`` stored in this DB."""
        with self._lock:
            row = self._conn.execute(
                "SELECT thread_id FROM run_threads ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row:
                return str(row[0])
            row2 = self._conn.execute(
                "SELECT thread_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 1"
            ).fetchone()
            return str(row2[0]) if row2 else None

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        channel_values: dict[str, Any] = {}
        for channel, version in versions.items():
            row = self._conn.execute(
                """
                SELECT type, blob FROM checkpoint_blobs
                WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                """,
                (thread_id, checkpoint_ns, channel, str(version)),
            ).fetchone()
            if row is None:
                continue
            btype, blob = row
            if btype != "empty":
                channel_values[channel] = self.serde.loads_typed((btype, blob))
        return channel_values

    def _load_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        rows = self._conn.execute(
            """
            SELECT task_id, channel, type, blob FROM checkpoint_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            ORDER BY task_path ASC, idx ASC
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchall()
        return [(task_id, channel, self.serde.loads_typed((wtype, blob))) for task_id, channel, wtype, blob in rows]

    def _row_to_tuple(
        self,
        thread_id: str,
        checkpoint_ns: str,
        row: tuple[Any, ...],
    ) -> CheckpointTuple:
        checkpoint_id, parent_id, ctype, cblob, mtype, mblob = row
        checkpoint_data: Checkpoint = self.serde.loads_typed((ctype, cblob))
        metadata: CheckpointMetadata = self.serde.loads_typed((mtype, mblob))
        channel_values = self._load_blobs(
            thread_id,
            checkpoint_ns,
            checkpoint_data.get("channel_versions") or {},
        )
        pending_writes = self._load_writes(thread_id, checkpoint_ns, checkpoint_id)
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint={**checkpoint_data, "channel_values": channel_values},
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        with self._lock:
            if checkpoint_id:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint,
                           metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint,
                           metadata_type, metadata
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()
            if row is None:
                return None
            return self._row_to_tuple(thread_id, checkpoint_ns, row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        query = (
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, "
            "type, checkpoint, metadata_type, metadata FROM checkpoints"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if config is not None:
            clauses.append("thread_id = ?")
            params.append(str(config["configurable"]["thread_id"]))
            if "checkpoint_ns" in config["configurable"]:
                clauses.append("checkpoint_ns = ?")
                params.append(str(config["configurable"]["checkpoint_ns"]))
            if cid := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cid)
        if before is not None and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY checkpoint_id DESC"

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        yielded = 0
        for full_row in rows:
            thread_id, checkpoint_ns = full_row[0], full_row[1]
            with self._lock:
                tup = self._row_to_tuple(thread_id, checkpoint_ns, full_row[2:])
            if filter and not all(tup.metadata.get(k) == v for k, v in filter.items()):
                continue
            yield tup
            yielded += 1
            if limit is not None and yielded >= limit:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        parent_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values", {})  # type: ignore[misc]

        ctype, cblob = self.serde.dumps_typed(c)
        mtype, mblob = self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))

        blob_rows: list[tuple[str, str, str, str, str, bytes]] = []
        for channel, version in new_versions.items():
            if channel in values:
                btype, bdata = self.serde.dumps_typed(values[channel])
            else:
                btype, bdata = ("empty", b"")
            blob_rows.append((thread_id, checkpoint_ns, channel, str(version), btype, bdata))

        with self._lock, self._conn:
            if blob_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    blob_rows,
                )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     type, checkpoint, metadata_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (thread_id, checkpoint_ns, c["id"], parent_id, ctype, cblob, mtype, mblob),
            )
            self._conn.execute(
                """
                INSERT INTO run_threads (thread_id, updated_at)
                VALUES (?, CAST(strftime('%s','now') AS INTEGER))
                ON CONFLICT(thread_id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (thread_id,),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": c["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        rows: list[tuple[str, str, str, str, int, str, str, bytes, str]] = []
        for idx, (channel, value) in enumerate(writes):
            mapped_idx = WRITES_IDX_MAP.get(channel, idx)
            wtype, wblob = self.serde.dumps_typed(value)
            rows.append(
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    task_id,
                    mapped_idx,
                    channel,
                    wtype,
                    wblob,
                    task_path,
                )
            )

        with self._lock, self._conn:
            for row in rows:
                if row[4] >= 0:
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO checkpoint_writes
                            (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                             channel, type, blob, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row,
                    )
                else:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO checkpoint_writes
                            (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                             channel, type, blob, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row,
                    )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self._conn:
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "run_threads"):
                self._conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
