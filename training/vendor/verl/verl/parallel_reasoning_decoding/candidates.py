# Copyright 2025 SenseNova-MARS contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Candidate set loader -- reads ``candidates.json`` once per process.

Used by both the rollout (``ssr_tool_agent_loop``) and the standalone
eval. Validates every entry on first call so a bad artifact fails loudly at
startup, not deep in a forward pass.

Resolution order for the path:
  1. explicit ``path`` arg
  2. env var ``SSR_CANDIDATES_PATH``
  3. packaged default ``library/candidates.json`` (next to this file)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

# This file lives at verl/verl/parallel_reasoning_decoding/candidates.py; the packaged
# candidates artifact default is verl/verl/parallel_reasoning_decoding/library/candidates.json.
HERE = Path(__file__).resolve().parent
DEFAULT_CANDIDATES_PATH = HERE / "library" / "candidates.json"


@lru_cache(maxsize=4)
def get_candidates(path: str | None = None) -> list[dict]:
    """Returns the candidate list. Each entry has:

      id, entry_id, raw_text, text, token_ids, n_tokens, expected_actions

    ``expected_actions`` (list[str]) is the action-faithfulness label; it is
    optional for backward compatibility with a candidates.json built before the
    field existed (defaults to []). The rollout loop ignores it.
    """
    p = Path(path or os.getenv("SSR_CANDIDATES_PATH") or DEFAULT_CANDIDATES_PATH)
    if not p.exists():
        raise FileNotFoundError(
            f"candidates.json not found at {p}. "
            "Run `python -m verl.parallel_reasoning_decoding.build_candidates "
            "--library-path <library.json> --tokenizer <model> --output <path>` first."
        )
    payload = json.loads(p.read_text())
    cands = payload["candidates"]
    if not cands:
        raise ValueError(f"candidates.json at {p} has empty 'candidates' list")
    wrap_tag = payload.get("wrap_tag", "thinking")
    if wrap_tag != "thinking":
        raise ValueError(f"Unsupported candidate wrap tag: {wrap_tag!r}; expected 'thinking'")
    open_tag, close_tag = f"<{wrap_tag}>", f"</{wrap_tag}>"
    for i, c in enumerate(cands):
        assert c["id"] == i, f"candidate {i}: dense id mismatch (got {c['id']})"
        eid = c.get("entry_id")
        assert isinstance(eid, str) and eid.startswith("r_"), (
            f"candidate {i}: missing/invalid entry_id (expected 'r_xxx', got {eid!r})"
        )
        assert isinstance(c["token_ids"], list) and all(isinstance(t, int) for t in c["token_ids"]), (
            f"candidate {i}: token_ids must be list[int]"
        )
        assert c["n_tokens"] == len(c["token_ids"]), (
            f"candidate {i}: n_tokens={c['n_tokens']} but len(token_ids)={len(c['token_ids'])}"
        )
        assert c["text"].startswith(open_tag) and c["text"].endswith(close_tag), (
            f"candidate {i}: text must be wrapped in {open_tag}...{close_tag}, got {c['text']!r}"
        )
        raw = c.get("raw_text")
        assert isinstance(raw, str) and raw, f"candidate {i}: missing raw_text"
        assert c["text"] == f"{open_tag}{raw}{close_tag}", (
            f"candidate {i}: text/raw_text mismatch"
        )
        # Soft check: expected_actions is optional (backward compat) but if present
        # must be a list of strings. Value membership is enforced at BUILD time.
        ea = c.get("expected_actions", [])
        assert isinstance(ea, list) and all(isinstance(a, str) for a in ea), (
            f"candidate {i}: expected_actions must be list[str], got {ea!r}"
        )
    return cands


@lru_cache(maxsize=4)
def get_candidates_meta(path: str | None = None) -> dict:
    """Returns the JSON header (everything but ``candidates``).

    Useful for logging the library snapshot at training startup and for the
    tokenizer-stamp consistency check.
    """
    p = Path(path or os.getenv("SSR_CANDIDATES_PATH") or DEFAULT_CANDIDATES_PATH)
    payload = json.loads(p.read_text())
    return {k: v for k, v in payload.items() if k != "candidates"}
