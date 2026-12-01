import numpy as np
import pytest


@pytest.fixture
def store():
    """A pgvector store on the compose.yaml database; skipped when Postgres is not running."""
    psycopg = pytest.importorskip("psycopg")
    from guidesearch.vectorstore import PgVectorStore

    try:
        s = PgVectorStore()
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (docker compose up -d)")
    yield s
    s.conn.execute("DELETE FROM chunk_embeddings WHERE index_key LIKE 'test:%'")


def test_sync_and_search_order_by_cosine(store):
    ids = ["a", "b", "c"]
    m = np.array([[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1]], dtype=np.float32)
    assert store.sync("test:demo", ids, m) is True
    assert store.sync("test:demo", ids, m) is False  # already complete
    assert store.search("test:demo", np.array([1, 0.1, 0], dtype=np.float32), 3) == ["a", "b", "c"]
    assert store.search("test:demo", np.array([0, 0, 1], dtype=np.float32), 1) == ["c"]
