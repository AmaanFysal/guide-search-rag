"""Download each manifest source once into data/raw/ and record it in data/raw/lock.json.

gov.uk pages are fetched through the gov.uk Content API, which returns the page body as
clean HTML with heading anchors plus the publisher's last-updated date.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from guidesearch.models import Source

GOVUK_CONTENT_API = "https://www.gov.uk/api/content"
USER_AGENT = "guidesearch-ingest/0.1"
REQUEST_DELAY_S = 0.5

RAW_EXTENSIONS = {"govuk": "json", "html": "html", "pdf": "pdf"}


def raw_path(raw_dir: Path, source: Source) -> Path:
    return raw_dir / f"{source.id}.{RAW_EXTENSIONS[source.kind]}"


def lock_path(raw_dir: Path) -> Path:
    return raw_dir / "lock.json"


def load_lock(raw_dir: Path) -> dict[str, dict]:
    path = lock_path(raw_dir)
    return json.loads(path.read_text()) if path.exists() else {}


@dataclass
class Fetched:
    content: bytes
    final_url: str
    title: str | None
    source_updated_at: str | None


def _fetch_govuk(client: httpx.Client, source: Source) -> Fetched:
    path = urlparse(source.url).path
    resp = client.get(f"{GOVUK_CONTENT_API}{path}")
    resp.raise_for_status()
    data = resp.json()
    doc_type = data.get("document_type")
    if doc_type in ("redirect", "gone"):
        raise ValueError(f"gov.uk reports '{doc_type}' for {source.url}; update the manifest")
    if not (data.get("details") or {}).get("body"):
        raise ValueError(f"gov.uk page has no body (document_type={doc_type}): {source.url}")
    return Fetched(
        content=resp.content,
        final_url=source.url,
        title=data.get("title"),
        source_updated_at=data.get("public_updated_at"),
    )


def _fetch_file(client: httpx.Client, source: Source) -> Fetched:
    resp = client.get(source.url)
    resp.raise_for_status()
    if source.kind == "pdf" and not resp.content.startswith(b"%PDF"):
        raise ValueError(f"expected a PDF but got {resp.headers.get('content-type')}")
    return Fetched(
        content=resp.content,
        final_url=str(resp.url),
        title=None,
        source_updated_at=resp.headers.get("last-modified"),
    )


def fetch_all(
    sources: list[Source],
    raw_dir: Path,
    *,
    refresh: bool = False,
    log=print,
) -> dict[str, dict]:
    """Fetch sources that are missing from raw_dir (or all of them with refresh=True).

    Returns the updated lock. Raises after trying every source if any of them failed.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    lock = load_lock(raw_dir)
    failures: list[str] = []

    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=30.0,
    ) as client:
        for source in sources:
            path = raw_path(raw_dir, source)
            if path.exists() and source.id in lock and not refresh:
                log(f"  skip   {source.id} (already fetched)")
                continue
            try:
                fetched = (
                    _fetch_govuk(client, source)
                    if source.kind == "govuk"
                    else _fetch_file(client, source)
                )
            except (httpx.HTTPError, ValueError) as exc:
                failures.append(f"{source.id}: {exc}")
                log(f"  FAIL   {source.id}: {exc}")
                continue

            path.write_bytes(fetched.content)
            lock[source.id] = {
                "url": source.url,
                "final_url": fetched.final_url,
                "title": fetched.title,
                "source_updated_at": fetched.source_updated_at,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "sha256": hashlib.sha256(fetched.content).hexdigest(),
                "bytes": len(fetched.content),
            }
            log(f"  fetch  {source.id} ({len(fetched.content):,} bytes)")
            time.sleep(REQUEST_DELAY_S)

    # Drop lock entries for sources removed from the manifest.
    known = {s.id for s in sources}
    lock = {k: v for k, v in sorted(lock.items()) if k in known}
    lock_path(raw_dir).write_text(json.dumps(lock, indent=2) + "\n")

    if failures:
        raise RuntimeError("Some sources failed to fetch:\n  " + "\n  ".join(failures))
    return lock
