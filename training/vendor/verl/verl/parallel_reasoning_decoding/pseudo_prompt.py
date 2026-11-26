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
"""Shared pseudo-candidate prompt + library helpers (vendored, self-contained).

Renders a system-prompt fragment that lists the N library
reasoning candidates and biases the model toward emitting one verbatim inside the
``<thinking>...</thinking>`` block (followed by the usual Hermes
``<tool_call>...</tool_call>`` or final ``<answer>...</answer>``).

IMPORTANT (default OFF): header injection only helps if the policy checkpoint
was trained/SFT'd to expect the library listing in its prompt. Injecting it
under a checkpoint that never saw it pushes the model out-of-distribution and it
tends to collapse to the no-search candidate. The caller controls dataset-side header injection explicitly.

Library file resolution (priority order):
  1. explicit ``path`` argument to ``load_library``
  2. ``SSR_LIBRARY_PATH`` environment variable
  3. ``DEFAULT_LIBRARY_PATH`` -- bundled snapshot next to this package
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PSEUDO_SYSTEM_PROMPT_HEADER = (
    "You reason step-by-step using one of the following {n} reasoning strategies.\n\n"
    "Available reasoning strategies:\n"
    "{entries}\n\n"
    "At each step, output your chosen reasoning strategy VERBATIM inside "
    "<thinking>...</thinking> tags, then issue the corresponding tool call inside "
    "<tool_call>...</tool_call> or give the final answer inside <answer>...</answer>. "
    "Do not modify or abbreviate the strategy text."
)

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parent / "library" / "library.json"


def load_library(path: str | Path | None = None) -> dict:
    """Load the entries dict from a library JSON file.

    Resolution priority: explicit ``path`` arg > ``SSR_LIBRARY_PATH`` env > default snapshot.
    """
    if path is None:
        path = os.environ.get("SSR_LIBRARY_PATH") or DEFAULT_LIBRARY_PATH
    from ssr.common.library import load_entries
    return load_entries(path, allow_bare=True)


def build_pseudo_system_prompt(library: dict, include_expected_actions: bool = False) -> str:
    """Render the candidate listing, optionally including expected action labels."""
    from ssr.common.library import descriptions
    entry_lines = "\n".join(descriptions(library, include_actions=include_expected_actions,
        omit_empty_actions=True, strip_text=False))
    header = PSEUDO_SYSTEM_PROMPT_HEADER
    prompt = header.format(n=len(library), entries=entry_lines)
    if include_expected_actions:
        prompt += (
            " Each strategy above shows its expected action in parentheses: once you pick a "
            "strategy, take that action (issue that tool call, or give the final answer)."
        )
    return prompt


def library_signature(library: dict) -> str:
    """Short stable hash of the library content (12 hex chars).

    Lets us later confirm a given dataset/checkpoint was built against the same
    library the rollout is using.
    """
    payload = json.dumps(
        {rid: library[rid]["text"] for rid in sorted(library.keys())},
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]
