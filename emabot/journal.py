"""Trade-journaal in SQLite: signalen, trades en agent-status."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,          -- live | backtest
    time        INTEGER NOT NULL,       -- open_time signaalcandle (ms)
    side        TEXT NOT NULL,
    features    TEXT NOT NULL,          -- json
    decision    TEXT NOT NULL,          -- taken | skipped | blocked
    phase       TEXT,
    reason      TEXT,
    chosen_rr   REAL,
    expected_r  REAL,
    model_rr    REAL,                   -- RR die het model het beste vond
    entry       REAL,
    stop        REAL,
    outcomes    TEXT,                   -- json {rr: R na fees}
    resolved    INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id   INTEGER,
    source      TEXT NOT NULL,
    side        TEXT NOT NULL,
    entry_time  INTEGER NOT NULL,
    entry       REAL NOT NULL,
    stop        REAL NOT NULL,
    target      REAL NOT NULL,
    rr          REAL NOT NULL,
    qty         REAL NOT NULL,
    exit_time   INTEGER,
    exit        REAL,
    reason      TEXT,
    pnl         REAL,
    fees        REAL,
    r           REAL,
    bars        INTEGER,
    balance_after REAL
);
CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_signals_resolved ON signals(resolved);
"""


class Journal:
    def __init__(self, path: str | Path):
        path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(signals)")}
        if "model_rr" not in cols:  # migratie van oudere databases
            self.db.execute("ALTER TABLE signals ADD COLUMN model_rr REAL")
        self.db.commit()

    def commit(self) -> None:
        self.db.commit()

    # ------------------------------------------------------------ kv
    def get(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv(key, value) VALUES(?, ?)", (key, json.dumps(value)))

    # ------------------------------------------------------------ signals
    def add_signal(self, source, time, side, features, decision, phase, reason, chosen_rr, expected_r, stop,
                   model_rr=None) -> int:
        cur = self.db.execute(
            "INSERT INTO signals(source,time,side,features,decision,phase,reason,chosen_rr,expected_r,stop,model_rr)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (source, time, side, json.dumps(features), decision, phase, reason, chosen_rr, expected_r, stop,
             model_rr),
        )
        return int(cur.lastrowid)

    def set_signal_entry(self, signal_id: int, entry: float) -> None:
        self.db.execute("UPDATE signals SET entry=? WHERE id=?", (entry, signal_id))

    def resolve_signal(self, signal_id: int, outcomes: dict | None) -> None:
        self.db.execute(
            "UPDATE signals SET outcomes=?, resolved=? WHERE id=?",
            (json.dumps({str(k): v for k, v in (outcomes or {}).items()}), 1 if outcomes else -1, signal_id),
        )

    def resolved_samples(self) -> list[tuple[dict, dict, float | None, float | None]]:
        """(features, outcomes, voorspelde R, RR van het model) per afgerond signaal."""
        rows = self.db.execute(
            "SELECT features, outcomes, expected_r, model_rr FROM signals WHERE resolved=1 ORDER BY time, id"
        ).fetchall()
        return [(json.loads(r["features"]), {float(k): v for k, v in json.loads(r["outcomes"]).items()},
                 r["expected_r"], r["model_rr"]) for r in rows]

    def sample(self, signal_id: int) -> tuple[dict, float | None, float | None]:
        r = self.db.execute("SELECT features, expected_r, model_rr FROM signals WHERE id=?", (signal_id,)).fetchone()
        return json.loads(r["features"]), r["expected_r"], r["model_rr"]

    def signals(self, source: str | None = None) -> list[sqlite3.Row]:
        q, args = "SELECT * FROM signals", ()
        if source:
            q, args = q + " WHERE source=?", (source,)
        return self.db.execute(q + " ORDER BY time, id", args).fetchall()

    # ------------------------------------------------------------ trades
    def open_trade(self, signal_id, source, side, entry_time, entry, stop, target, rr, qty) -> int:
        cur = self.db.execute(
            "INSERT INTO trades(signal_id,source,side,entry_time,entry,stop,target,rr,qty)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (signal_id, source, side, entry_time, entry, stop, target, rr, qty),
        )
        return int(cur.lastrowid)

    def close_trade(self, trade_id, exit_time, exit, reason, pnl, fees, r, bars, balance_after) -> None:
        self.db.execute(
            "UPDATE trades SET exit_time=?, exit=?, reason=?, pnl=?, fees=?, r=?, bars=?, balance_after=?"
            " WHERE id=?",
            (exit_time, exit, reason, pnl, fees, r, bars, balance_after, trade_id),
        )

    def trades(self, source: str | None = None, closed_only: bool = True) -> list[sqlite3.Row]:
        q, conds, args = "SELECT * FROM trades", [], []
        if source:
            conds.append("source=?")
            args.append(source)
        if closed_only:
            conds.append("exit_time IS NOT NULL")
        if conds:
            q += " WHERE " + " AND ".join(conds)
        return self.db.execute(q + " ORDER BY entry_time, id", args).fetchall()
