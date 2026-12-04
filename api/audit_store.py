"""
SQLite WAL Audit & Dual-Rater Cohen's Kappa Store for SynapsePulse.
Tracks every epoch inspection, clinician artifact override/rollback, and two-rater IED annotations.
"""
from __future__ import annotations

import json
import pathlib
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

DEFAULT_DB = pathlib.Path(__file__).resolve().parent.parent / "data" / "synapse_audit.sqlite3"


def _connect(db_path: pathlib.Path = DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    return con


def init_db(db_path: pathlib.Path = DEFAULT_DB) -> None:
    con = _connect(db_path)
    try:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS epoch_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                preset_id TEXT NOT NULL,
                montage TEXT NOT NULL,
                rejection_reason TEXT NOT NULL,
                rejected INTEGER NOT NULL,
                override_applied INTEGER NOT NULL,
                snr_db REAL NOT NULL,
                quality_score REAL NOT NULL,
                spike_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dual_annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch_ref TEXT NOT NULL,
                rater_a_label TEXT NOT NULL,
                rater_b_label TEXT NOT NULL,
                note TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        # Seed 6 realistic baseline dual-rater clinical annotations if empty
        count = con.execute("SELECT COUNT(*) FROM dual_annotations").fetchone()[0]
        if count == 0:
            now = datetime.now(timezone.utc).isoformat()
            seed_rows = [
                ("EP-001", "CLEAN", "CLEAN", "Occipital alpha eyes-closed"),
                ("EP-002", "IED_SPIKE", "IED_SPIKE", "Left C3 sharp wave confirmed"),
                ("EP-003", "EOG_BLINK", "EOG_BLINK", "Frontal blink rejected"),
                ("EP-004", "EMG_MUSCLE", "EMG_MUSCLE", "Temporalis jaw clench"),
                ("EP-005", "IED_SPIKE", "IED_SPIKE", "Biphasic spike-and-wave"),
                ("EP-006", "EMG_MUSCLE", "IED_SPIKE", "Borderline high-freq transient"),
            ]
            con.executemany(
                "INSERT INTO dual_annotations (epoch_ref, rater_a_label, rater_b_label, note, created_at) VALUES (?,?,?,?,?)",
                [(r[0], r[1], r[2], r[3], now) for r in seed_rows],
            )
        con.commit()
    finally:
        con.close()


def log_epoch_run(preset_id: str, analysis: Dict[str, Any], db_path: pathlib.Path = DEFAULT_DB) -> int:
    con = _connect(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        cur = con.execute(
            """
            INSERT INTO epoch_runs
            (preset_id, montage, rejection_reason, rejected, override_applied, snr_db, quality_score, spike_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                preset_id,
                analysis["montage"],
                analysis["rejection_reason"],
                int(analysis["rejected"]),
                int(analysis["override_applied"]),
                float(analysis["snr_db"]),
                float(analysis["quality_score"]),
                len(analysis["spikes"]),
                now,
            ),
        )
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def add_annotation(
    epoch_ref: str,
    rater_a: str,
    rater_b: str,
    note: str = "",
    db_path: pathlib.Path = DEFAULT_DB,
) -> int:
    con = _connect(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        cur = con.execute(
            "INSERT INTO dual_annotations (epoch_ref, rater_a_label, rater_b_label, note, created_at) VALUES (?,?,?,?,?)",
            (epoch_ref, rater_a, rater_b, note, now),
        )
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def compute_cohens_kappa(db_path: pathlib.Path = DEFAULT_DB) -> Dict[str, Any]:
    con = _connect(db_path)
    try:
        rows = con.execute("SELECT rater_a_label, rater_b_label FROM dual_annotations").fetchall()
        n = len(rows)
        if n == 0:
            return {"n_pairs": 0, "observed_agreement": 0.0, "cohens_kappa": 0.0}
        labels = sorted({r[0] for r in rows} | {r[1] for r in rows})
        po = sum(1 for r in rows if r[0] == r[1]) / n
        pe = 0.0
        for lab in labels:
            pa = sum(1 for r in rows if r[0] == lab) / n
            pb = sum(1 for r in rows if r[1] == lab) / n
            pe += pa * pb
        kappa = 1.0 if abs(1.0 - pe) < 1e-9 else (po - pe) / (1.0 - pe)
        return {
            "n_pairs": n,
            "observed_agreement": round(po, 4),
            "cohens_kappa": round(kappa, 4),
        }
    finally:
        con.close()


def list_audit_summary(db_path: pathlib.Path = DEFAULT_DB) -> Dict[str, Any]:
    con = _connect(db_path)
    try:
        runs = [dict(r) for r in con.execute("SELECT * FROM epoch_runs ORDER BY id DESC LIMIT 20").fetchall()]
        annots = [dict(r) for r in con.execute("SELECT * FROM dual_annotations ORDER BY id DESC LIMIT 20").fetchall()]
        return {
            "runs": runs,
            "annotations": annots,
            "agreement": compute_cohens_kappa(db_path),
        }
    finally:
        con.close()
