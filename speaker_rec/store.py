import sqlite3
from pathlib import Path

import numpy as np

DEFAULT_DB = Path.home() / ".speaker_rec" / "speakers.db"
EMB_DIM = 192


def _connect(db_path=DEFAULT_DB):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS speakers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source TEXT,
            embedding BLOB NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_speakers_name ON speakers(name)")
    conn.commit()
    return conn


def _emb_to_blob(embedding):
    return embedding.astype(np.float32).tobytes()


def _blob_to_emb(blob):
    return np.frombuffer(blob, dtype=np.float32)


def add_speaker(name, embedding, source_file=None, db_path=DEFAULT_DB):
    conn = _connect(db_path)
    conn.execute(
        "INSERT INTO speakers (name, source, embedding) VALUES (?, ?, ?)",
        (name, str(source_file) if source_file else None, _emb_to_blob(embedding)),
    )
    conn.commit()
    conn.close()


def get_all_embeddings(db_path=DEFAULT_DB):
    conn = _connect(db_path)
    rows = conn.execute("SELECT name, source, embedding FROM speakers").fetchall()
    conn.close()
    if not rows:
        return np.empty((0, EMB_DIM), dtype=np.float32), []
    embeddings = np.array([_blob_to_emb(r[2]) for r in rows])
    metadata = [{"name": r[0], "source": r[1]} for r in rows]
    return embeddings, metadata


def list_speakers(db_path=DEFAULT_DB):
    conn = _connect(db_path)
    rows = conn.execute(
        "SELECT name, COUNT(*) as clips, GROUP_CONCAT(source) as sources FROM speakers GROUP BY name"
    ).fetchall()
    conn.close()
    return [{"name": r[0], "clips": r[1], "sources": r[2].split(",") if r[2] else []} for r in rows]


def delete_speaker(name, db_path=DEFAULT_DB):
    conn = _connect(db_path)
    deleted = conn.execute("DELETE FROM speakers WHERE name = ?", (name,)).rowcount
    conn.commit()
    conn.close()
    return deleted
