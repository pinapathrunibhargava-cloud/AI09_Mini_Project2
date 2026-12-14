"""SQLite backing store and knowledge-base search for Helpdesk MCP tools."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MINI_PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = MINI_PROJECT_DIR / "datasets" / "kb_articles.json"
DEFAULT_SEED_TICKETS_PATH = MINI_PROJECT_DIR / "datasets" / "seed_tickets.json"
DEFAULT_DB_PATH = MINI_PROJECT_DIR / "outputs" / "helpdesk_tickets.db"

VALID_PRIORITIES = {"P1", "P2", "P3", "P4"}
VALID_STATUSES = {"open", "in_progress", "resolved", "closed"}
SLA_BY_PRIORITY = {
    "P1": "15 minutes initial response SLA",
    "P2": "2 hours initial response SLA",
    "P3": "1 business day SLA",
    "P4": "3 business days SLA",
}


class HelpdeskDatabase:
    """Thread-safe SQLite ticket database and TF-IDF KB retriever."""

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        kb_path: Path = DEFAULT_KB_PATH,
        seed_path: Path = DEFAULT_SEED_TICKETS_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        self.kb_path = Path(kb_path)
        self.seed_path = Path(seed_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.kb_articles: List[Dict[str, str]] = self._load_kb()
        self._vectorizer = TfidfVectorizer(stop_words="english")
        corpus = [f"{a['title']} {a['category']} {a['content']}" for a in self.kb_articles]
        self._kb_matrix = self._vectorizer.fit_transform(corpus) if corpus else None

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    customer_email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    resolution_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            if count == 0 and self.seed_path.exists():
                seed_rows = json.loads(self.seed_path.read_text(encoding="utf-8"))
                for row in seed_rows:
                    conn.execute(
                        """
                        INSERT INTO tickets
                        (ticket_id, customer_email, subject, description, priority, status,
                         resolution_note, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["ticket_id"],
                            row["customer_email"],
                            row["subject"],
                            row["description"],
                            row["priority"],
                            row["status"],
                            row.get("resolution_note", ""),
                            row["created_at"],
                            row["updated_at"],
                        ),
                    )
            conn.commit()

    def _load_kb(self) -> List[Dict[str, str]]:
        if not self.kb_path.exists():
            return []
        return json.loads(self.kb_path.read_text(encoding="utf-8"))

    def search_kb(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        clean_q = (query or "").strip()
        if not clean_q:
            return {"ok": False, "error": "Query cannot be empty.", "articles": []}
        if not self.kb_articles or self._kb_matrix is None:
            return {"ok": True, "query": clean_q, "articles": []}

        q_vec = self._vectorizer.transform([clean_q])
        sims = cosine_similarity(q_vec, self._kb_matrix).flatten()
        q_tokens = set(re.findall(r"[a-z0-9]+", clean_q.lower()))

        scored: List[tuple[float, Dict[str, str]]] = []
        for idx, art in enumerate(self.kb_articles):
            text_lower = f"{art['article_id']} {art['title']} {art['content']}".lower()
            overlap = sum(1 for tok in q_tokens if tok in text_lower)
            combined = float(sims[idx]) + (0.05 * overlap)
            if combined > 0.08:
                scored.append((combined, art))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits = [
            {
                "article_id": art["article_id"],
                "title": art["title"],
                "category": art["category"],
                "content": art["content"],
                "relevance_score": round(score, 4),
            }
            for score, art in scored[: max(1, min(top_k, 5))]
        ]
        return {"ok": True, "query": clean_q, "count": len(hits), "articles": hits}

    def get_ticket_details(self, ticket_id: str) -> Dict[str, Any]:
        tid = (ticket_id or "").strip().upper()
        if not re.fullmatch(r"TCK-\d{4,6}", tid):
            return {"ok": False, "found": False, "error": f"Invalid ticket ID format: '{ticket_id}'."}
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
            if row is None:
                return {"ok": True, "found": False, "ticket_id": tid, "error": f"Ticket {tid} not found."}
            return {"ok": True, "found": True, "ticket": dict(row)}

    def check_ticket_status(self, ticket_id: str) -> Dict[str, Any]:
        details = self.get_ticket_details(ticket_id)
        if not details.get("found"):
            return details
        t = details["ticket"]
        return {
            "ok": True,
            "found": True,
            "ticket_id": t["ticket_id"],
            "status": t["status"],
            "priority": t["priority"],
            "sla": SLA_BY_PRIORITY.get(t["priority"], "Standard SLA"),
            "updated_at": t["updated_at"],
            "resolution_note": t["resolution_note"],
        }

    def create_support_ticket(
        self,
        customer_email: str,
        subject: str,
        description: str,
        priority: str = "P3",
    ) -> Dict[str, Any]:
        email = (customer_email or "").strip().lower()
        subj = (subject or "").strip()
        desc = (description or "").strip()
        prio = (priority or "P3").strip().upper()

        if not re.fullmatch(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", email):
            return {"ok": False, "error": f"Invalid customer_email: '{customer_email}'."}
        if len(subj) < 4 or len(subj) > 160:
            return {"ok": False, "error": "Subject must be between 4 and 160 characters."}
        if len(desc) < 5 or len(desc) > 1000:
            return {"ok": False, "error": "Description must be between 5 and 1000 characters."}
        if prio not in VALID_PRIORITIES:
            return {"ok": False, "error": f"Priority must be one of {sorted(VALID_PRIORITIES)}."}

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute("SELECT ticket_id FROM tickets").fetchall()
            nums = []
            for r in rows:
                m = re.search(r"(\d+)$", r["ticket_id"])
                if m:
                    nums.append(int(m.group(1)))
            next_num = (max(nums) + 1) if nums else 1001
            new_id = f"TCK-{next_num}"
            conn.execute(
                """
                INSERT INTO tickets
                (ticket_id, customer_email, subject, description, priority, status,
                 resolution_note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (new_id, email, subj, desc, prio, "open", "", now, now),
            )
            conn.commit()
            created = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (new_id,)).fetchone()
        return {"ok": True, "created": True, "ticket": dict(created)}

    def update_ticket_status(
        self,
        ticket_id: str,
        new_status: str,
        resolution_note: str = "",
    ) -> Dict[str, Any]:
        tid = (ticket_id or "").strip().upper()
        status_clean = (new_status or "").strip().lower()
        note = (resolution_note or "").strip()

        if not re.fullmatch(r"TCK-\d{4,6}", tid):
            return {"ok": False, "error": f"Invalid ticket ID format: '{ticket_id}'."}
        if status_clean not in VALID_STATUSES:
            return {"ok": False, "error": f"Invalid status '{new_status}'. Allowed: {sorted(VALID_STATUSES)}."}

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
            if existing is None:
                return {"ok": False, "found": False, "error": f"Ticket {tid} not found."}
            final_note = note if note else existing["resolution_note"]
            conn.execute(
                "UPDATE tickets SET status = ?, resolution_note = ?, updated_at = ? WHERE ticket_id = ?",
                (status_clean, final_note, now, tid),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
        return {"ok": True, "updated": True, "previous_status": existing["status"], "ticket": dict(updated)}

