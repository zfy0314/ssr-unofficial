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
"""Tokenize a candidate library into the ``candidates.json`` artifact.

Reads the library JSON (an ``entries`` dict keyed by stable library IDs), wraps
each ``text`` in ``<thinking>...</thinking>``, tokenizes with the provided tokenizer,
and writes the deterministic, dense-indexed candidate set the rollout/loss read.

The candidates MUST be tokenized with the EXACT tokenizer of the policy model.
The round-trip decode check below is the build-time guard against BPE-merge /
tokenizer drift -- it fails loudly here rather than silently at training step 0.

Usage:
    python -m verl.parallel_reasoning_decoding.build_candidates \\
        --library-path /path/to/library.json \\
        --tokenizer /path/to/policy-model \\
        --output verl/verl/parallel_reasoning_decoding/library/candidates.json

Env:
    SSR_LIBRARY_PATH overrides --library-path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional

from verl.parallel_reasoning_decoding.actions import ACTION_VOCAB

HERE = Path(__file__).resolve().parent
DEFAULT_LIBRARY_PATH = HERE / "library" / "library.json"
DEFAULT_OUTPUT_PATH = HERE / "library" / "candidates.json"
# The policy tokenizer. Override with --tokenizer for a different checkpoint.
DEFAULT_TOKENIZER = "Qwen/Qwen3-VL-4B-Instruct"


def build_candidates(
    library_path: Path,
    tokenizer_path: str,
    output_path: Path,
) -> dict:
    """Tokenize ``library_path`` and write ``output_path``. Return the payload.

    Raises ``SystemExit`` on empty library, empty candidate set, or tokenizer
    round-trip mismatch (anything that would silently produce broken candidates
    is treated as a hard error).
    """
    from transformers import AutoTokenizer

    from ssr.common.library import load_entries, tokenize_entries
    entries = load_entries(library_path)

    wrap_tag = "thinking"

    # Deterministic ordering: alphabetical by library entry_id. Stable across
    # rebuilds even if timestamps tie or get edited.
    sorted_entry_ids = sorted(entries.keys())

    print(f"Loading tokenizer: {tokenizer_path}")
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    encoded = tokenize_entries(entries, tok, sort_keys=True, tag=wrap_tag, check_roundtrip=True)
    candidates: list[dict] = []
    for entry_id in sorted_entry_ids:
        raw_text = (entries[entry_id].get("text") or "").strip()
        if not raw_text:
            print(f"  [skip] empty text for {entry_id}")
            continue
        wrapped = f"<{wrap_tag}>{raw_text}</{wrap_tag}>"
        token_ids = encoded[entry_id]
        # Action-faithfulness labels: carry the candidate's expected_actions through to
        # candidates.json (pure metadata; does NOT affect token_ids/text so rollout
        # tokens stay byte-identical). Fail loud on a typo'd action token -- catches it
        # here, not silently at reward time. Empty/missing is allowed (unlabelled
        # candidate -> the faithfulness reward treats such turns as faithful-by-default).
        expected_actions = list(entries[entry_id].get("expected_actions") or [])
        bad = [a for a in expected_actions if a not in ACTION_VOCAB]
        if bad:
            raise SystemExit(
                f"entry {entry_id}: expected_actions {bad!r} not in ACTION_VOCAB "
                f"{sorted(ACTION_VOCAB)!r}"
            )
        candidates.append(
            {
                "id": len(candidates),
                "entry_id": entry_id,
                "raw_text": raw_text,
                "text": wrapped,
                "token_ids": token_ids,
                "n_tokens": len(token_ids),
                "expected_actions": expected_actions,
            }
        )

    if not candidates:
        raise SystemExit("no candidates built (all entries empty?)")

    snapshot_at = max(
        (
            entries[eid].get("updated_at") or entries[eid].get("created_at") or ""
            for eid in sorted_entry_ids
        ),
        default="",
    )
    payload = {
        "n": len(candidates),
        "tokenizer": tokenizer_path,
        "wrap_tag": wrap_tag,
        "library_source": str(library_path.resolve()),
        "library_snapshot_at": snapshot_at,
        "build_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidates": candidates,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))

    n_tokens = [c["n_tokens"] for c in candidates]
    n_tokens.sort()
    print(f"\nWrote {len(candidates)} candidates -> {output_path}")
    print(f"Library source:   {payload['library_source']}")
    print(f"Library snapshot: {snapshot_at}")
    print(
        f"Token-length distribution: "
        f"min={n_tokens[0]} med={n_tokens[len(n_tokens) // 2]} max={n_tokens[-1]}"
    )
    for c in candidates:
        print(
            f"  [{c['id']:>2}] entry_id={c['entry_id']}  "
            f"n_tokens={c['n_tokens']:>2}  actions={c['expected_actions']}  "
            f"{c['raw_text'][:80]}"
        )
    unlabelled = [c["entry_id"] for c in candidates if not c["expected_actions"]]
    if unlabelled:
        print(
            f"[warn] {len(unlabelled)} candidate(ies) have empty expected_actions "
            f"(treated as faithful-by-default by the reward): {unlabelled}"
        )

    return payload


def main(
    default_library_path: Optional[Path] = DEFAULT_LIBRARY_PATH,
    default_output_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
    default_tokenizer: str = DEFAULT_TOKENIZER,
) -> None:
    """CLI entry point.

    The ``--library-path`` flag and ``SSR_LIBRARY_PATH`` env var override
    ``default_library_path``.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    lib_default = os.getenv("SSR_LIBRARY_PATH") or (
        str(default_library_path) if default_library_path else None
    )
    ap.add_argument(
        "--library-path",
        default=lib_default,
        required=lib_default is None,
        help="Path to the candidate library.json. Default: %(default)s",
    )
    ap.add_argument("--tokenizer", default=default_tokenizer)
    ap.add_argument(
        "--output",
        default=str(default_output_path) if default_output_path else "candidates.json",
    )
    args = ap.parse_args()

    build_candidates(
        library_path=Path(args.library_path),
        tokenizer_path=args.tokenizer,
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
