"""Cola de revisión humana sobre SQLite.

Regla de enrutamiento: un ticket se queda en revisión si el modelo no está
seguro, si es urgente o si cae en 'other'. Lo demás se aprueba solo, pero
queda registrado y se puede auditar.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .schema import Category, Priority, TriageResult

DEFAULT_THRESHOLD = 0.75


@dataclass(frozen=True)
class RoutingPolicy:
    confidence_threshold: float = DEFAULT_THRESHOLD
    review_urgent: bool = True
    review_other: bool = True

    def needs_review(self, r: TriageResult) -> tuple[bool, str]:
        if r.confidence < self.confidence_threshold:
            return True, f"confianza {r.confidence:.2f} < {self.confidence_threshold}"
        if self.review_urgent and r.priority == Priority.URGENT:
            return True, "prioridad urgente"
        if self.review_other and r.category == Category.OTHER:
            return True, "categoría 'other'"
        return False, "auto-aprobado"


SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    pred_category TEXT NOT NULL,
    pred_priority TEXT NOT NULL,
    summary TEXT NOT NULL,
    confidence REAL NOT NULL,
    rationale TEXT,
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending_review', 'auto_approved', 'reviewed')),
    route_reason TEXT,
    final_category TEXT,
    final_priority TEXT,
    reviewer TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ReviewQueue:
    def __init__(self, path: str | Path = "triage.db", policy: RoutingPolicy | None = None):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.policy = policy or RoutingPolicy()

    def add(self, ticket_id: str, text: str, result: TriageResult, model: str) -> str:
        review, reason = self.policy.needs_review(result)
        status = "pending_review" if review else "auto_approved"
        final_cat = None if review else result.category.value
        final_pri = None if review else result.priority.value
        self.conn.execute(
            """INSERT OR REPLACE INTO tickets
               (id, text, pred_category, pred_priority, summary, confidence, rationale, model,
                status, route_reason, final_category, final_priority, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ticket_id, text, result.category.value, result.priority.value, result.summary,
             result.confidence, result.rationale, model, status, reason, final_cat, final_pri, _now()),
        )
        self.conn.commit()
        return status

    def pending(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tickets WHERE status='pending_review' ORDER BY "
            "CASE pred_priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, "
            "confidence ASC"
        ).fetchall()

    def decide(self, ticket_id: str, category: Category, priority: Priority, reviewer: str = "human") -> None:
        cur = self.conn.execute(
            """UPDATE tickets SET status='reviewed', final_category=?, final_priority=?,
               reviewer=?, reviewed_at=? WHERE id=?""",
            (Category(category).value, Priority(priority).value, reviewer, _now(), ticket_id),
        )
        if cur.rowcount == 0:
            raise KeyError(ticket_id)
        self.conn.commit()

    def all(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()

    def stats(self) -> dict:
        rows = self.conn.execute("SELECT status, COUNT(*) n FROM tickets GROUP BY status").fetchall()
        counts = {r["status"]: r["n"] for r in rows}
        reviewed = self.conn.execute(
            "SELECT SUM(pred_category = final_category) agree, COUNT(*) n FROM tickets WHERE status='reviewed'"
        ).fetchone()
        return {
            "total": sum(counts.values()),
            "pending_review": counts.get("pending_review", 0),
            "auto_approved": counts.get("auto_approved", 0),
            "reviewed": counts.get("reviewed", 0),
            "reviewer_agreement": (reviewed["agree"] / reviewed["n"]) if reviewed["n"] else None,
        }
