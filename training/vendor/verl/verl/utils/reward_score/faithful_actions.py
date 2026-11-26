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
"""Action-faithfulness reward for parallel reasoning decoding / candidate-selection training.

Each turn the SSR agent loop forces the policy to pick one of N
``<thinking>`` reasoning candidates from the library, then free-generates
an action (``<tool_call>{...}</tool_call>`` or ``<answer>...</answer>``) after
``</thinking>``. Every library candidate is labelled with an ``expected_actions``
list (see :mod:`verl.parallel_reasoning_decoding.actions`). A turn is *faithful* when the
action it actually emits is one of its selected candidate's expected actions.

This module re-derives the per-turn candidate from the injected ``<thinking>`` blocks
in the decoded response by exact string matching against the library, rather than
reading ``candidate_picks`` --
those are not reliably present in ``non_tensor_batch`` at reward-computation time.

Semantics (locked): **all-or-nothing** (the bonus is awarded iff EVERY assistant
turn is faithful) and **strict-unmatched** (a turn whose ``<thinking>`` does not
match any library candidate -- including a turn where the candidate was skipped by the
response-length budget guard -- counts as UNFAITHFUL). A matched candidate with an
empty ``expected_actions`` label is treated as faithful-by-default (the candidate is
simply not yet labelled).

The format reward calls this diagnostic when the action-faithfulness bonus is enabled.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Turn boundary in the decoded response (mirrors reward_loop._validate_format_from_response).
_ASSISTANT_SEP = "<|im_start|>assistant"
_IM_END = "<|im_end|>"
_THINK_RE = re.compile(r"<thinking>(.*?)</thinking>", re.DOTALL)
_TOOLCALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Sentinel action for a <tool_call> whose JSON name can't be parsed (never in any
# expected_actions list, so it forces the turn unfaithful).
_MALFORMED_ACTION = "<malformed_tool_call>"


@lru_cache(maxsize=8)
def _load_faithful_map(
    path: str | None = None, library_path: str | None = None
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """``{ text.strip() : expected_actions }``, as a hashable tuple-of-pairs.

    Two sources (callers wrap the result in ``dict()``):

    * ``library_path is not None`` (freeform **pseudo-candidate** runs): read the
      candidates straight from ``library.json`` via
      :func:`verl.parallel_reasoning_decoding.pseudo_prompt.load_library` -- no tokenizer,
      no ``candidates.json`` tokenization step. A ``""`` value means "resolve from
      ``SSR_LIBRARY_PATH`` env / packaged default" (same as ``None`` to
      ``load_library``). This is the path used by the verbatim gate + the
      action-faithfulness bonus in pseudo mode.
    * ``library_path is None`` (SSR candidate decoding runs): read from
      ``candidates.json`` via
      :func:`verl.parallel_reasoning_decoding.candidates.get_candidates` (explicit arg >
      ``SSR_CANDIDATES_PATH`` > packaged default), so reward scoring uses the same
      tokenized candidate artifact as rollout decoding.
    """
    if library_path is not None:
        from verl.parallel_reasoning_decoding.pseudo_prompt import load_library

        entries = load_library(library_path or None)  # "" -> env / packaged default
        pairs: list[tuple[str, tuple[str, ...]]] = []
        for entry in entries.values():
            raw = (entry.get("text") or "").strip()
            if raw:
                pairs.append((raw, tuple(entry.get("expected_actions") or [])))
        return tuple(pairs)

    from verl.parallel_reasoning_decoding.candidates import get_candidates

    cands = get_candidates(path)
    pairs = []
    for c in cands:
        raw = (c.get("raw_text") or "").strip()
        if raw:
            pairs.append((raw, tuple(c.get("expected_actions") or [])))
    return tuple(pairs)


def _faithful_map(
    candidates_path: str | None, library_path: str | None = None
) -> dict[str, tuple[str, ...]] | None:
    """dict view of the faithful map, or ``None`` if the source can't be loaded."""
    try:
        return dict(_load_faithful_map(candidates_path, library_path))
    except Exception as e:  # noqa: BLE001 - a missing/broken map must never crash the reward
        logger.warning(
            "faithful_actions: could not load candidate map (candidates_path=%r, "
            "library_path=%r): %s; faithfulness bonus will be 0.0 this batch",
            candidates_path, library_path, e,
        )
        return None


def _turn_actions(turn: str) -> list[str]:
    """Action name(s) emitted in one assistant turn.

    A well-formed agent turn ends in exactly one action: either ``<tool_call>``(s)
    or an ``<answer>``. Returns every tool_call name; if there is no tool_call but
    an ``<answer>`` is present, returns ``["answer"]``; otherwise ``[]`` (no action).
    A ``<tool_call>`` whose JSON can't be parsed contributes ``_MALFORMED_ACTION``.

    """
    actions: list[str] = []
    for block in _TOOLCALL_RE.findall(turn):
        try:
            name = json.loads(block.strip()).get("name")
        except (json.JSONDecodeError, AttributeError):
            name = None
        actions.append(name if isinstance(name, str) and name else _MALFORMED_ACTION)
    if actions:
        return actions
    if _ANSWER_RE.search(turn):
        return ["answer"]
    return []


def faithful_diagnostics(
    solution_str: str, candidates_path: str | None = None, library_path: str | None = None,
) -> dict:
    """Per-trajectory faithfulness breakdown (pure; used by the scorer + the wandb hook).

    Candidate source: ``library_path`` (freeform pseudo-candidate: read library.json
    directly) when not ``None``, else ``candidates_path`` (SSR: candidates.json).

    Returns ``{all_faithful, n_turns, n_faithful, n_unmatched}``:
      * ``n_turns``     -- assistant turns in the response.
      * ``n_faithful``  -- turns whose emitted action(s) are all in the selected
        candidate's expected_actions (or an unlabelled matched candidate).
      * ``n_unmatched`` -- turns whose candidate span matched no library candidate
        (includes candidate-skipped turns); each such turn is UNFAITHFUL (strict).
      * ``all_faithful``-- ``n_turns > 0 and n_faithful == n_turns`` (all-or-nothing).

    """
    fmap = _faithful_map(candidates_path, library_path)
    turns = [t for t in (solution_str or "").split(_ASSISTANT_SEP) if t.strip()]
    n_turns = len(turns)
    if fmap is None or n_turns == 0:
        return {"all_faithful": False, "n_turns": n_turns, "n_faithful": 0, "n_unmatched": n_turns}

    candidate_re = _THINK_RE
    n_faithful = 0
    n_unmatched = 0
    for turn in turns:
        end = turn.find(_IM_END)
        if end != -1:
            turn = turn[:end]
        m = candidate_re.search(turn)
        inner = m.group(1).strip() if m else None
        if inner is None or inner not in fmap:
            # No injected library candidate (free/skipped span) -> unfaithful (strict).
            n_unmatched += 1
            continue
        expected = fmap[inner]
        if not expected:
            # Matched but unlabelled candidate -> faithful-by-default.
            n_faithful += 1
            continue
        actions = _turn_actions(turn)
        if actions and all(a in expected for a in actions):
            n_faithful += 1
    return {
        "all_faithful": n_faithful == n_turns,
        "n_turns": n_turns,
        "n_faithful": n_faithful,
        "n_unmatched": n_unmatched,
    }


