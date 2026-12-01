"""Load and validate data/manifest.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import yaml

from guidesearch.models import Kind, Source


class ManifestError(ValueError):
    pass


def load_manifest(path: Path) -> list[Source]:
    raw = yaml.safe_load(path.read_text())
    defaults: dict = raw.get("defaults") or {}
    entries: list[dict] = raw.get("documents") or []
    if not entries:
        raise ManifestError(f"{path}: no documents listed")

    sources: list[Source] = []
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        where = f"{path}: documents[{i}]"
        for key in ("id", "kind", "url", "publisher"):
            if not entry.get(key):
                raise ManifestError(f"{where}: missing '{key}'")
        if entry["id"] in seen:
            raise ManifestError(f"{where}: duplicate id '{entry['id']}'")
        seen.add(entry["id"])
        if entry["kind"] not in get_args(Kind):
            raise ManifestError(f"{where}: unknown kind '{entry['kind']}'")
        if entry["kind"] == "html" and not entry.get("selector"):
            raise ManifestError(f"{where}: html sources need a 'selector'")

        merged = {**defaults.get(entry["kind"], {}), **entry}
        sources.append(
            Source(
                id=merged["id"],
                kind=merged["kind"],
                url=merged["url"],
                publisher=merged["publisher"],
                title=merged.get("title"),
                selector=merged.get("selector"),
                drop_headings=tuple(merged.get("drop_headings") or ()),
                drop_selectors=tuple(merged.get("drop_selectors") or ()),
            )
        )
    return sources
