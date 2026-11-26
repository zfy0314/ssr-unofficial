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
"""Teacher-forced candidate scoring and categorical selection for SSR rollouts.

Probe the multimodal prefix length, score each candidate's token log-probabilities,
and sample from their length-normalized scores. Scoring uses temperature zero only
for the unused next token; candidate selection and action generation are sampled.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Union

import torch

# The training engine adapter returns SGLang input-token logprob records.
PostFn = Callable[[str, dict], Awaitable[dict]]

# Candidate sets come in two shapes across callers:
#   * dict[entry_id -> token_ids]
#   * list[{"entry_id", "token_ids"}]  (loaded from candidates.json)
CandidateSet = Union[dict[str, list[int]], list[dict]]
SAMPLING_TEMP_FLOOR = 1e-3


def _candidate_items(candidates: CandidateSet) -> list[tuple[str, list[int]]]:
    """Normalize either candidate shape to an ordered ``[(key, token_ids)]`` list.

    Dict input -> sorted by key (deterministic across processes). List input ->
    file order (the dense-indexed ``candidates.json`` order the loss relies on).
    The returned order is the order results come back in.
    """
    if isinstance(candidates, dict):
        return [(k, candidates[k]) for k in sorted(candidates)]
    return [(c["entry_id"], c["token_ids"]) for c in candidates]


async def probe_origin_prefix_len(
    post: PostFn,
    url: str,
    prefix_tokens: list[int],
    image_data: list[str],
) -> int:
    """Probe SGLang for ``len(origin_input_ids)`` of the given prefix.

    With multimodal ``image_data``, SGLang's tokenizer collapses the client's
    pre-expanded ``<|image_pad|>`` runs into placeholder counts that differ from
    ``len(prefix_tokens)``. The SGLang-side prefix length ``P'`` must be learned
    at runtime to set a safe ``logprob_start_len`` for the per-candidate scoring
    requests (using ``len(prefix_tokens) - 1`` overshoots ``P'`` and newer
    SGLang rejects it with HTTP 400).

    Sends the prefix alone with ``logprob_start_len=0`` and reads
    ``len(meta_info["input_token_logprobs"])`` -- that's ``P'``. Also warms the
    prefix KV cache so the per-candidate prefills hit cached tokens.
    """
    payload: dict[str, Any] = {
        "input_ids": prefix_tokens,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    if image_data:
        payload["image_data"] = image_data
    out = await post(url, payload)
    return len(out["meta_info"]["input_token_logprobs"])


def _entry_logprob(entry: Any) -> float:
    """Pull the logprob out of one ``input_token_logprobs`` record.

    SGLang records are ``(logprob, token_id, _)`` tuples (this repo) or older
    bare ``[logprob, ...]`` lists; element 0 is the logprob in both. A scalar
    record (some backends) is taken as-is. A ``None`` logprob is a hard error
    (it would silently corrupt the fp64 sum).
    """
    lp = entry[0] if isinstance(entry, (list, tuple)) else entry
    if lp is None:
        raise RuntimeError("score_candidates: encountered a None token logprob in input_token_logprobs")
    return float(lp)


def _extract_cand_lp(
    in_lp: list,
    cand_ids: list[int],
    key: str,
    logprob_start_len: int,
    verify_ids: bool = False,
) -> dict[str, Any]:
    """Slice the K candidate logprobs out of one item's ``input_token_logprobs``.

    ``in_lp[0]`` is the logprob of the token at ``logprob_start_len`` (the
    prefix's last token); entries ``[1 : 1+K]`` are the K candidate-token
    logprobs. Sum in fp64. Returns ``seq_lp``, ``mean_lp`` and the per-token
    ``per_token_lp`` list (the rollout uses the latter to fill the chosen span's
    ``response_logprobs``). Token alignment is checked before returning scores.

    ``verify_ids`` (set only when the caller supplies a *derived* ``P'`` via
    ``origin_prefix_len``): assert the K sliced records' token ids equal
    ``cand_ids``. The length check below catches an OVERSHOT ``P'`` (newer SGLang
    400s, or fewer than K records come back), but an UNDERSHOT ``P'`` returns K
    records that are silently SHIFTED toward the prefix -- passing the length
    check while reading the wrong logprobs. When SGLang records carry token ids
    (``(logprob, token_id, _)``), this turns that silent corruption into a loud
    failure so the caller re-probes. Off by default -> the always-probe path is
    byte-identical.
    """
    K = len(cand_ids)
    cand_lp = in_lp[1 : 1 + K]
    if len(cand_lp) != K:
        raise RuntimeError(
            f"score_candidates: expected {K} candidate logprobs for {key!r}, "
            f"got {len(cand_lp)} (in_lp len={len(in_lp)}, "
            f"logprob_start_len={logprob_start_len}). "
            f"SGLang logprob_start_len semantics may have changed."
        )
    if verify_ids:
        for i, (entry, want) in enumerate(zip(cand_lp, cand_ids)):
            tok = entry[1] if isinstance(entry, (list, tuple)) and len(entry) >= 2 else None
            if tok is not None and int(tok) != int(want):
                raise RuntimeError(
                    f"score_candidates: token-id mismatch for {key!r} at offset {i} "
                    f"(got {int(tok)}, want {int(want)}, logprob_start_len={logprob_start_len}); "
                    f"the supplied origin_prefix_len is stale -- re-probe required."
                )
    per_token_lp = [_entry_logprob(entry) for entry in cand_lp]
    total = 0.0
    for lp in per_token_lp:
        total += lp
    return {"seq_lp": total, "mean_lp": total / K, "per_token_lp": per_token_lp}


async def _score_one(
    post: PostFn,
    url: str,
    prefix_tokens: list[int],
    image_data: list[str],
    key: str,
    cand_ids: list[int],
    logprob_start_len: int,
    verify_ids: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Score one candidate continuation. Returns ``(key, {seq_lp, mean_lp, per_token_lp})``."""
    payload: dict[str, Any] = {
        "input_ids": prefix_tokens + cand_ids,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        "return_logprob": True,
        "logprob_start_len": logprob_start_len,
    }
    if image_data:
        payload["image_data"] = image_data

    try:
        body = await post(url, payload)
    except Exception as exc:
        # Wrap with candidate context so logs point at the failing candidate;
        # the transport already exhausted its own retry budget.
        raise RuntimeError(
            f"score_candidates: scoring failed for candidate {key!r}: "
            f"{type(exc).__name__}: {exc!r}"
        ) from exc

    in_lp = body["meta_info"]["input_token_logprobs"]
    return key, _extract_cand_lp(in_lp, cand_ids, key, logprob_start_len, verify_ids)


async def score_candidates(
    post: PostFn,
    url: str,
    prefix_tokens: list[int],
    image_data: list[str],
    candidates: CandidateSet,
    *,
    origin_prefix_len: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Score candidates serially against a freshly probed multimodal prefix.

    A caller may supply the prefix length from a separate, timed probe of the
    same prefix. Serial prefill bounds the live image-encoding memory footprint.
    """
    if origin_prefix_len is None:
        origin_prefix_len = await probe_origin_prefix_len(post, url, prefix_tokens, image_data)
    logprob_start_len = origin_prefix_len - 1
    scored = []
    for key, cand_ids in _candidate_items(candidates):
        scored.append(await _score_one(
            post, url, prefix_tokens, image_data, key, cand_ids, logprob_start_len
        ))
    return {key: vals for key, vals in scored}


def select_candidate(
    mean_lps: list[float],
    temperature: float,
    *,
    generator: torch.Generator | None = None,
) -> tuple[int, float]:
    """Pick one candidate index from per-candidate length-normalized logprobs.

    The single selection rule shared by eval and the RL training rollout:

      * ``temperature <= 0`` -> deterministic ``argmax(mean_lp)`` (greedy eval).
      * ``temperature  > 0`` -> categorical draw over
        ``softmax(mean_lp / max(temperature, SAMPLING_TEMP_FLOOR))`` via
        ``torch.multinomial``.

    Returns ``(chosen_idx, sampled_logp)`` where ``sampled_logp = log pi_T(chosen)``
    under the (floored) length-normalized softmax -- the rollout policy the
    candidate-PPO ratio recomputes against. fp64 throughout.

    Callers that must always sample (the RL rollout, which needs a genuine
    categorical ``sampled_logp`` for PPO) pass a strictly-positive temperature;
    passing ``temperature=0`` is how eval requests greedy/argmax selection.
    """
    mean_lp = torch.tensor([float(x) for x in mean_lps], dtype=torch.float64)
    t_eff = max(float(temperature), SAMPLING_TEMP_FLOOR)
    scaled = mean_lp / t_eff
    log_pi = scaled - torch.logsumexp(scaled, dim=-1)
    if float(temperature) <= 0.0:
        chosen_idx = int(torch.argmax(mean_lp).item())
    else:
        chosen_idx = int(torch.multinomial(torch.exp(log_pi), num_samples=1, generator=generator).item())
    return chosen_idx, float(log_pi[chosen_idx].item())
