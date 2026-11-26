"""Stable hashing and atomic durable JSON helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import orjson


def canonical_bytes(value: Any) -> bytes:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def semantic_hash(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, orjson.dumps(value, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS) + b"\n")


def write_jsonl(path: Path, records: Iterable[Any]) -> None:
    payload = b"".join(orjson.dumps(record) + b"\n" for record in records)
    atomic_write_bytes(path, payload)


def append_jsonl(path: Path, record: Any, *, fsync: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(orjson.dumps(record) + b"\n")
        stream.flush()
        if fsync:
            os.fsync(stream.fileno())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("rb") as stream:
        return [orjson.loads(line) for line in stream if line.strip()]

from .common.io import sha256_bytes, sha256_file, atomic_write_bytes
