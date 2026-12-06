"""
SQLite persistence layer for the SME Reconciliation Sprint.
Stores all 4 source CSV datasets (invoices, bank_statement, mobile_money_statement,
zig_usd_rates) plus reconciliation runs and flagged problems.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS invoices_raw (
                invoice_id TEXT PRIMARY KEY,
                invoice_date TEXT,
                customer_name TEXT,
                description TEXT,
                currency TEXT,
                amount REAL,
                due_date TEXT
            );
            CREATE TABLE IF NOT EXISTS bank_statement_raw (
                record_id TEXT PRIMARY KEY,
                date TEXT,
                description TEXT,
                reference TEXT,
                debit REAL,
                credit REAL,
                currency TEXT
            );
            CREATE TABLE IF NOT EXISTS mobile_money_raw (
                record_id TEXT PRIMARY KEY,
                date TEXT,
                transaction_type TEXT,
                counterparty TEXT,
                counterparty_number TEXT,
                amount REAL,
                currency TEXT,
                reference TEXT
            );
            CREATE TABLE IF NOT EXISTS zig_usd_rates_raw (
                date TEXT PRIMARY KEY,
                zig_per_usd REAL
            );
            CREATE TABLE IF NOT EXISTS reconciliation_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_label TEXT NOT NULL,
                summary_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reconciled_problems (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                category TEXT,
                record_id TEXT,
                date TEXT,
                party TEXT,
                currency TEXT,
                original_amount REAL,
                fx_rate REAL,
                amount_usd REAL,
                linked_ids TEXT,
                reason TEXT,
                FOREIGN KEY (run_id) REFERENCES reconciliation_runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    s = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s.encode("utf-8"), 100_000)
    return f"{s}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, hex_dk = stored_hash.split("$", 1)
        expected = _hash_password(password, salt)
        return hmac.compare_digest(expected, stored_hash)
    except Exception:
        return False


def seed_default_users(db_path: Path) -> None:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    defaults = [
        ("admin", "Admin@2026", "admin", "SME Finance Admin"),
        ("judge", "Judge@2026", "judge", "CAIMEx Demo Judge"),
    ]
    with _connect(db_path) as conn:
        for username, pwd, role, full_name in defaults:
            existing = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, full_name, created_at) VALUES (?, ?, ?, ?, ?)",
                    (username, _hash_password(pwd), role, full_name, now),
                )


def authenticate_user(db_path: Path, username: str, password: str) -> Optional[Dict[str, str]]:
    if not db_path.exists():
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT username, password_hash, role, full_name FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return None
        return {
            "username": row["username"],
            "role": row["role"],
            "full_name": row["full_name"],
        }


def _to_float_or_none(v: Any) -> float | None:
    s = str(v or "").replace(",", "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def ingest_csvs(
    db_path: Path,
    invoices_bytes: bytes,
    bank_bytes: bytes,
    momo_bytes: bytes,
    rates_bytes: bytes,
) -> Dict[str, int]:
    init_db(db_path)
    inv_rows = list(csv.DictReader(io.StringIO(invoices_bytes.decode("utf-8-sig"))))
    bank_rows = list(csv.DictReader(io.StringIO(bank_bytes.decode("utf-8-sig"))))
    momo_rows = list(csv.DictReader(io.StringIO(momo_bytes.decode("utf-8-sig"))))
    rate_rows = list(csv.DictReader(io.StringIO(rates_bytes.decode("utf-8-sig"))))

    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO invoices_raw
            (invoice_id, invoice_date, customer_name, description, currency, amount, due_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.get("invoice_id", "").strip(),
                    r.get("invoice_date", "").strip(),
                    r.get("customer_name", "").strip(),
                    r.get("description", "").strip(),
                    r.get("currency", "").strip(),
                    _to_float_or_none(r.get("amount")) or 0.0,
                    r.get("due_date", "").strip(),
                )
                for r in inv_rows
                if r.get("invoice_id", "").strip()
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO bank_statement_raw
            (record_id, date, description, reference, debit, credit, currency)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.get("record_id", "").strip(),
                    r.get("date", "").strip(),
                    r.get("description", "").strip(),
                    r.get("reference", "").strip(),
                    _to_float_or_none(r.get("debit")),
                    _to_float_or_none(r.get("credit")),
                    r.get("currency", "").strip(),
                )
                for r in bank_rows
                if r.get("record_id", "").strip()
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO mobile_money_raw
            (record_id, date, transaction_type, counterparty, counterparty_number, amount, currency, reference)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.get("record_id", "").strip(),
                    r.get("date", "").strip(),
                    r.get("transaction_type", "").strip(),
                    r.get("counterparty", "").strip(),
                    r.get("counterparty_number", "").strip(),
                    _to_float_or_none(r.get("amount")) or 0.0,
                    r.get("currency", "").strip(),
                    r.get("reference", "").strip(),
                )
                for r in momo_rows
                if r.get("record_id", "").strip()
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO zig_usd_rates_raw (date, zig_per_usd)
            VALUES (?, ?)
            """,
            [
                (
                    r.get("date", "").strip(),
                    _to_float_or_none(r.get("zig_per_usd")) or 0.0,
                )
                for r in rate_rows
                if r.get("date", "").strip()
            ],
        )

    return get_db_stats(db_path)


def save_reconciliation_run(
    db_path: Path,
    source_label: str,
    result: Dict[str, Any],
) -> int:
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO reconciliation_runs (created_at, source_label, summary_json) VALUES (?, ?, ?)",
            (now, source_label, json.dumps(result.get("summary", {}))),
        )
        run_id = int(cur.lastrowid)
        conn.executemany(
            """
            INSERT INTO reconciled_problems
            (run_id, category, record_id, date, party, currency, original_amount, fx_rate, amount_usd, linked_ids, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    p.get("category"),
                    p.get("record_id"),
                    p.get("date"),
                    p.get("party"),
                    p.get("currency"),
                    p.get("original_amount"),
                    p.get("fx_rate"),
                    p.get("amount_usd"),
                    p.get("linked_ids"),
                    p.get("reason"),
                )
                for p in result.get("problems", [])
            ],
        )
    return run_id


def get_db_stats(db_path: Path) -> Dict[str, int]:
    if not db_path.exists():
        return {
            "invoices_raw": 0,
            "bank_statement_raw": 0,
            "mobile_money_raw": 0,
            "zig_usd_rates_raw": 0,
            "reconciliation_runs": 0,
            "reconciled_problems": 0,
        }
    with _connect(db_path) as conn:
        tables = [
            "invoices_raw",
            "bank_statement_raw",
            "mobile_money_raw",
            "zig_usd_rates_raw",
            "reconciliation_runs",
            "reconciled_problems",
        ]
        stats: Dict[str, int] = {}
        for t in tables:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {t}").fetchone()
            stats[t] = int(row["cnt"]) if row else 0
        return stats


def list_runs(db_path: Path, limit: int = 10) -> List[Dict[str, Any]]:
    if not db_path.exists():
        return []
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT run_id, created_at, source_label, summary_json FROM reconciliation_runs ORDER BY run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "run_id": r["run_id"],
                "created_at": r["created_at"],
                "source_label": r["source_label"],
                "summary": json.loads(r["summary_json"]),
            }
            for r in rows
        ]
