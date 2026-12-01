"""pgvector-backed store for chunk embeddings.

One table holds every embedding set, keyed by `index_key`: chunk strategy, embedding model
and a hash of the exact indexed texts (the same hash that names the local .npy cache). A
retriever syncs its set on startup: if the rows for its key are missing or incomplete,
they are rewritten from the embeddings it already computed. Changing the chunks, the
headers or the model therefore gives a new key, and old sets stay until dropped.

Search is an exact scan ordered by cosine distance (`<=>`). At about 750 chunks per set
this takes a few milliseconds and returns the same ranking as the in-memory version. An
approximate index (HNSW) only pays off at a much larger corpus, and would make results
depend on index parameters.
"""

from __future__ import annotations

import os

import numpy as np

DEFAULT_URL = "postgresql://guidesearch:guidesearch@localhost:5433/guidesearch"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


class PgVectorStore:
    def __init__(self, url: str | None = None):
        import psycopg
        from pgvector.psycopg import register_vector

        self.conn = psycopg.connect(url or database_url(), autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                index_key text NOT NULL,
                position integer NOT NULL,
                chunk_id text NOT NULL,
                embedding vector NOT NULL,
                PRIMARY KEY (index_key, position)
            )
            """
        )

    def count(self, index_key: str) -> int:
        row = self.conn.execute(
            "SELECT count(*) FROM chunk_embeddings WHERE index_key = %s", (index_key,)
        ).fetchone()
        return row[0]

    def sync(self, index_key: str, ids: list[str], matrix: np.ndarray) -> bool:
        """Make the stored set for `index_key` match `ids`/`matrix`. Returns True if written."""
        if self.count(index_key) == len(ids):
            return False
        with self.conn.transaction():
            self.conn.execute("DELETE FROM chunk_embeddings WHERE index_key = %s", (index_key,))
            with self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunk_embeddings (index_key, position, chunk_id, embedding) "
                    "VALUES (%s, %s, %s, %s)",
                    [
                        (index_key, i, cid, vec.astype(np.float32))
                        for i, (cid, vec) in enumerate(zip(ids, matrix, strict=True))
                    ],
                )
        return True

    def search(self, index_key: str, query: np.ndarray, k: int) -> list[str]:
        rows = self.conn.execute(
            "SELECT chunk_id FROM chunk_embeddings WHERE index_key = %s "
            "ORDER BY embedding <=> %s, position LIMIT %s",
            (index_key, query.astype(np.float32), k),
        ).fetchall()
        return [r[0] for r in rows]
