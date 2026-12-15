"""SQLite persistence: sessions, papers, chunks, QA history, settings, evaluation runs."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .models import Chunk, Paper, Session

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, name TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS papers(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, title TEXT, filename TEXT, sha256 TEXT,
  n_pages INTEGER, authors TEXT, abstract TEXT, year TEXT, ocr_pages INTEGER DEFAULT 0,
  n_tables INTEGER DEFAULT 0, n_figures INTEGER DEFAULT 0, path TEXT, created_at TEXT,
  UNIQUE(session_id, sha256));
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL, session_id TEXT NOT NULL,
  page INTEGER, page_label TEXT, section TEXT, kind TEXT, text TEXT, idx INTEGER, meta TEXT,
  FOREIGN KEY(paper_id) REFERENCES papers(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS ix_chunks_session ON chunks(session_id);
CREATE INDEX IF NOT EXISTS ix_chunks_paper ON chunks(paper_id);
CREATE TABLE IF NOT EXISTS qa_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, question TEXT, answer TEXT, abstained INTEGER,
  faithfulness REAL, retrieval_ms REAL, total_ms REAL, n_claims INTEGER, n_unsupported INTEGER,
  provider TEXT, payload TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS eval_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, payload TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, kind TEXT, detail TEXT, created_at TEXT);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self.conn() as c:
            c.executescript(SCHEMA)
        if not self.list_sessions():
            self.create_session("Default workspace", "default")

    @contextmanager
    def conn(self):
        with self._lock:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA foreign_keys=ON")
            try:
                yield c
                c.commit()
            finally:
                c.close()

    # ---- sessions ----
    def create_session(self, name: str, sid: str | None = None) -> Session:
        sid = sid or uuid.uuid4().hex[:8]
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO sessions VALUES(?,?,?)", (sid, name, now()))
        return Session(sid, name, now())

    def list_sessions(self) -> list[Session]:
        with self.conn() as c:
            return [Session(**dict(r)) for r in c.execute("SELECT * FROM sessions ORDER BY created_at")]

    def delete_session(self, sid: str) -> list[str]:
        """Deletes the session and its data; returns stored file paths so callers can remove them."""
        with self.conn() as c:
            paths = [r["path"] for r in c.execute("SELECT path FROM papers WHERE session_id=?", (sid,))]
            c.execute("DELETE FROM papers WHERE session_id=?", (sid,))
            c.execute("DELETE FROM chunks WHERE session_id=?", (sid,))
            c.execute("DELETE FROM qa_log WHERE session_id=?", (sid,))
            c.execute("DELETE FROM sessions WHERE id=?", (sid,))
        return paths

    # ---- papers ----
    def find_paper_by_hash(self, sid: str, sha: str) -> Paper | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM papers WHERE session_id=? AND sha256=?", (sid, sha)).fetchone()
        return Paper(**dict(r)) if r else None

    def add_paper(self, p: Paper) -> int:
        with self.conn() as c:
            cur = c.execute(
                "INSERT INTO papers(session_id,title,filename,sha256,n_pages,authors,abstract,year,ocr_pages,"
                "n_tables,n_figures,path,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (p.session_id, p.title, p.filename, p.sha256, p.n_pages, p.authors, p.abstract, p.year,
                 p.ocr_pages, p.n_tables, p.n_figures, p.path, now()))
            return cur.lastrowid

    def list_papers(self, sid: str) -> list[Paper]:
        with self.conn() as c:
            return [Paper(**dict(r)) for r in c.execute("SELECT * FROM papers WHERE session_id=? ORDER BY id", (sid,))]

    def get_paper(self, pid: int) -> Paper | None:
        with self.conn() as c:
            r = c.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
        return Paper(**dict(r)) if r else None

    def delete_paper(self, pid: int) -> str | None:
        with self.conn() as c:
            r = c.execute("SELECT path FROM papers WHERE id=?", (pid,)).fetchone()
            c.execute("DELETE FROM chunks WHERE paper_id=?", (pid,))
            c.execute("DELETE FROM papers WHERE id=?", (pid,))
        return r["path"] if r else None

    # ---- chunks ----
    def add_chunks(self, rows: list[dict]) -> None:
        with self.conn() as c:
            c.executemany(
                "INSERT INTO chunks(paper_id,session_id,page,page_label,section,kind,text,idx,meta) "
                "VALUES(:paper_id,:session_id,:page,:page_label,:section,:kind,:text,:idx,:meta)",
                [{**r, "meta": json.dumps(r.get("meta", {}))} for r in rows])

    def get_chunks(self, sid: str, paper_ids: list[int] | None = None, kinds: list[str] | None = None) -> list[Chunk]:
        q = ("SELECT c.*, p.title AS title FROM chunks c JOIN papers p ON p.id=c.paper_id WHERE c.session_id=?")
        args: list = [sid]
        if paper_ids is not None:
            if not paper_ids:
                return []
            q += f" AND c.paper_id IN ({','.join('?' * len(paper_ids))})"; args += list(paper_ids)
        if kinds:
            q += f" AND c.kind IN ({','.join('?' * len(kinds))})"; args += list(kinds)
        with self.conn() as c:
            rows = c.execute(q + " ORDER BY c.paper_id, c.page, c.idx", args).fetchall()
        out = []
        for r in rows:
            d = dict(r); d["meta"] = json.loads(d["meta"] or "{}")
            out.append(Chunk(**d))
        return out

    def get_chunk(self, cid: int) -> Chunk | None:
        with self.conn() as c:
            r = c.execute("SELECT c.*, p.title AS title FROM chunks c JOIN papers p ON p.id=c.paper_id WHERE c.id=?",
                          (cid,)).fetchone()
        if not r:
            return None
        d = dict(r); d["meta"] = json.loads(d["meta"] or "{}")
        return Chunk(**d)

    # ---- qa log / activity / stats ----
    def log_qa(self, sid: str, rec: dict) -> None:
        with self.conn() as c:
            c.execute(
                "INSERT INTO qa_log(session_id,question,answer,abstained,faithfulness,retrieval_ms,total_ms,"
                "n_claims,n_unsupported,provider,payload,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (sid, rec["question"], rec["answer"], int(rec["abstained"]), rec["faithfulness"], rec["retrieval_ms"],
                 rec["total_ms"], rec["n_claims"], rec["n_unsupported"], rec["provider"],
                 json.dumps(rec.get("payload", {}), default=str), now()))

    def qa_history(self, sid: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM qa_log WHERE session_id=? ORDER BY id DESC LIMIT ?", (sid, limit))]

    def log_activity(self, sid: str, kind: str, detail: str) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO activity(session_id,kind,detail,created_at) VALUES(?,?,?,?)", (sid, kind, detail, now()))

    def recent_activity(self, sid: str, limit: int = 10) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM activity WHERE session_id=? ORDER BY id DESC LIMIT ?", (sid, limit))]

    def stats(self, sid: str) -> dict:
        with self.conn() as c:
            one = lambda q, *a: c.execute(q, a).fetchone()[0]
            return {
                "papers": one("SELECT COUNT(*) FROM papers WHERE session_id=?", sid),
                "pages": one("SELECT COALESCE(SUM(n_pages),0) FROM papers WHERE session_id=?", sid),
                "chunks": one("SELECT COUNT(*) FROM chunks WHERE session_id=?", sid),
                "questions": one("SELECT COUNT(*) FROM qa_log WHERE session_id=?", sid),
                "avg_retrieval_ms": one("SELECT COALESCE(AVG(retrieval_ms),0) FROM qa_log WHERE session_id=?", sid),
                "avg_total_ms": one("SELECT COALESCE(AVG(total_ms),0) FROM qa_log WHERE session_id=?", sid),
                "avg_faithfulness": one("SELECT COALESCE(AVG(faithfulness),0) FROM qa_log WHERE session_id=? AND abstained=0", sid),
                "abstained": one("SELECT COUNT(*) FROM qa_log WHERE session_id=? AND abstained=1", sid),
            }

    # ---- settings / eval ----
    def get_settings(self) -> dict:
        with self.conn() as c:
            return {r["key"]: json.loads(r["value"]) for r in c.execute("SELECT * FROM settings")}

    def set_settings(self, d: dict) -> None:
        with self.conn() as c:
            c.executemany("INSERT OR REPLACE INTO settings VALUES(?,?)", [(k, json.dumps(v)) for k, v in d.items()])

    def save_eval_run(self, name: str, payload: dict) -> None:
        with self.conn() as c:
            c.execute("INSERT INTO eval_runs(name,payload,created_at) VALUES(?,?,?)", (name, json.dumps(payload), now()))
