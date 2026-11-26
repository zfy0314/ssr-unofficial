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
"""SSR agent loop with selection from a reasoning-candidate library.

A drop-in subclass of :class:`ToolAgentLoop`. When
``actor_rollout_ref.rollout.parallel_reasoning_decoding.enable`` is set, BEFORE each
free-generation step the policy is forced to pick one of N pre-tokenized
``<thinking>...</thinking>`` candidates: every candidate is teacher-forced scored via
the SGLang engine (``score_input_logprobs``), length-normalized to ``mean_lp``,
and one is sampled from ``softmax(mean_lp / T)``. The chosen candidate's tokens
are appended to the running sequence with ``response_mask = [1, 0, ..., 0]`` (the
candidate PPO term lives at ``span_start``; the K-1 interior tokens are masked out --
this is the unbiasedness anchor). Free generation then emits the Hermes
action (``<tool_call>...</tool_call>`` or ``<answer>...</answer>``) after
``</thinking>``. The candidate spans are recorded into
``extra_fields["reasoning_candidate_spans"]`` for the candidate-level PPO objective in the
FSDP actor (:mod:`verl.parallel_reasoning_decoding.candidate_ppo_override`).

Toggle by selecting this agent loop (``rollout.agent.default_agent_loop=
ssr_tool_agent``) plus a pointer to the candidate library
(``rollout.parallel_reasoning_decoding.candidates_path``). SGLang-only.
"""

from __future__ import annotations

import copy
import logging
import os

from verl.parallel_reasoning_decoding import (
    engine_post_fn,
    get_candidates,
    get_candidates_meta,
    probe_origin_prefix_len,
    score_candidates,
    select_candidate,
)
from verl.parallel_reasoning_decoding.pseudo_prompt import build_pseudo_system_prompt, load_library, library_signature
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.utils.profiler import simple_timer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("ssr_tool_agent")
class SSRToolAgentLoop(ToolAgentLoop):
    # Defaults; overwritten in init_class when the feature is enabled.
    _cd_initialized: bool = False  # subclass-own init guard (NOT the inherited _class_initialized)
    _cd_enable: bool = False
    _cd_candidates = None
    _cd_temperature: float = 1.0
    _cd_inject_pseudo_header: bool = False
    _cd_max_cand_len: int = 0
    _cd_pseudo_header: str = ""
    @classmethod
    def init_class(cls, config, tokenizer, processor, **kwargs):
        # Sets up tools/tokenizer/parser/response_length (idempotent — ToolAgentLoop has its own guard).
        super().init_class(config, tokenizer, processor, **kwargs)
        if cls.__dict__.get("_cd_initialized"):
            return
        cls._cd_initialized = True

        cd = config.actor_rollout_ref.rollout.get("parallel_reasoning_decoding", {})
        cls._cd_enable = bool(cd.get("enable", False))
        if not cls._cd_enable:
            logger.warning(
                "SSRToolAgentLoop selected but parallel_reasoning_decoding.enable is False; "
                "behaving as a plain ToolAgentLoop."
            )
            return

        # SGLang-only: the teacher-forced scoring uses the SGLang engine API.
        rollout_name = config.actor_rollout_ref.rollout.get("name", None)
        if rollout_name != "sglang":
            raise ValueError(
                f"parallel_reasoning_decoding requires the SGLang rollout backend "
                f"(actor_rollout_ref.rollout.name=='sglang'); got {rollout_name!r}."
            )

        cls._cd_temperature = float(cd.get("temperature", 1.0))
        cls._cd_inject_pseudo_header = bool(cd.get("inject_pseudo_header", False))
        candidates_path = cd.get("candidates_path", None) or None
        cls._cd_candidates = get_candidates(candidates_path)  # validates + lru-caches; fail loud at startup
        cls._cd_max_cand_len = max(c["n_tokens"] for c in cls._cd_candidates)

        # Tokenizer-stamp consistency check: candidates must be tokenized with the policy tokenizer.
        try:
            meta = get_candidates_meta(candidates_path)
            stamp = meta.get("tokenizer", "")
            model_path = config.actor_rollout_ref.model.get("path", "")
            if stamp and model_path and os.path.basename(str(stamp).rstrip("/")) != os.path.basename(
                str(model_path).rstrip("/")
            ):
                logger.warning(
                    "parallel_reasoning_decoding: candidates.json tokenizer stamp %r != model path %r. "
                    "Ensure candidates were tokenized with the policy tokenizer (rebuild via "
                    "`python -m verl.parallel_reasoning_decoding.build_candidates`).",
                    stamp, model_path,
                )
        except Exception:  # noqa: BLE001 - the stamp check is advisory
            logger.debug("parallel_reasoning_decoding: tokenizer-stamp check skipped", exc_info=True)

        if cls._cd_inject_pseudo_header:
            library = load_library(cd.get("library_path", None) or None)
            cls._cd_pseudo_header = build_pseudo_system_prompt(library)
            logger.info(
                "parallel_reasoning_decoding: inject_pseudo_header=True (library entries=%d signature=%s)",
                len(library), library_signature(library),
            )

        logger.warning(
            "SSRToolAgentLoop ACTIVE: N=%d temperature=%.3f max_cand_len=%d inject_pseudo_header=%s",
            len(cls._cd_candidates), cls._cd_temperature,
            cls._cd_max_cand_len, cls._cd_inject_pseudo_header,
        )

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        # Per-trajectory accumulators (a fresh instance is created per sample).
        self._candidate_spans: list[dict] = []
        self._candidate_picks: list[dict] = []
        if self._cd_enable and self._cd_inject_pseudo_header and self._cd_pseudo_header:
            kwargs = dict(kwargs)
            kwargs["raw_prompt"] = self._prepend_header(list(kwargs["raw_prompt"]))

        output = await super().run(sampling_params, **kwargs)

        if self._candidate_spans:
            output.extra_fields["reasoning_candidate_spans"] = self._candidate_spans
            output.extra_fields["candidate_picks"] = self._candidate_picks
        return output

    def _prepend_header(self, messages: list) -> list:
        """Prepend the library pseudo-header to the first user message (idempotent)."""
        header = self._cd_pseudo_header
        messages = copy.deepcopy(messages)
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                if not content.startswith(header):
                    msg["content"] = f"{header}\n\n{content}"
                return messages
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if not text.startswith(header):
                            block["text"] = f"{header}\n\n{text}"
                        return messages
                content.insert(0, {"type": "text", "text": header})
                return messages
        return messages

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination: bool = False):
        # Pick a fresh reasoning candidate before each action. If the response budget
        # cannot fit another candidate, continue with free generation for that turn.
        if self._cd_enable:
            # Record candidate-scoring time separately from action generation and tool calls.
            with simple_timer("candidate_pick", agent_data.metrics):
                await self._candidate_pick_and_append(agent_data, sampling_params)
        return await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)

    async def _candidate_pick_and_append(self, agent_data, sampling_params: dict) -> None:
        """Score N candidates against the current prefix, sample one, append its tokens.

        Faithful scheme: ``response_mask = [1, 0, ..., 0]`` over the span; the span
        metadata (rel_start, K, chosen_idx, all_mean_lp_old, T) is recorded for the
        candidate-level PPO objective. On any scoring failure we skip the candidate for
        this turn and fall back to ordinary free generation.
        """
        candidates = self._cd_candidates
        if not candidates:
            return
        # Budget guard: leave room for the candidate + some free-gen tokens.
        if len(agent_data.response_mask) + self._cd_max_cand_len + 1 >= self.response_length:
            return

        post = engine_post_fn(self.server_manager, agent_data.request_id)
        try:
            with simple_timer("candidate_probe", agent_data.metrics):
                pprime = await probe_origin_prefix_len(
                    post, "", agent_data.prompt_ids, agent_data.image_data
                )
            with simple_timer("candidate_score", agent_data.metrics):
                scores = await score_candidates(
                    post, "", agent_data.prompt_ids, agent_data.image_data, candidates,
                    origin_prefix_len=pprime,
                )
        except Exception as e:  # noqa: BLE001 - never let a scoring blip kill the rollout
            logger.warning(
                "parallel_reasoning_decoding: candidate scoring failed (req=%s turn=%s): %s; skipping candidate this turn",
                agent_data.request_id, agent_data.assistant_turns, e,
            )
            return

        mean_lps = [scores[c["entry_id"]]["mean_lp"] for c in candidates]
        idx, sampled_logp = select_candidate(mean_lps, max(self._cd_temperature, 1e-3))
        cand = candidates[idx]
        toks = list(cand["token_ids"])
        K = len(toks)
        rel_start = len(agent_data.response_mask)

        # Confirm the first candidate selection at the default WARN logging level.
        if not type(self).__dict__.get("_cd_logged_first_pick"):
            type(self)._cd_logged_first_pick = True
            logger.warning(
                "parallel_reasoning_decoding: first candidate pick fired -> chose %s (idx %d of %d, K=%d)",
                cand["entry_id"], idx, len(candidates), K,
            )

        agent_data.prompt_ids += toks
        agent_data.response_mask += [1] + [0] * (K - 1)
        # Keep response_logprobs aligned ONLY when the rollout tracks logprobs
        # (mirrors ToolAgentLoop, which appends only when the server returns log_probs).
        if sampling_params.get("logprobs", False):
            agent_data.response_logprobs += [float(sampled_logp)] + [0.0] * (K - 1)

        self._candidate_spans.append({
            "rel_start": rel_start,
            "K": K,
            "chosen_idx": idx,
            "all_mean_lp_old": [float(x) for x in mean_lps],
            "temperature": float(self._cd_temperature),
            "entry_id": cand["entry_id"],
        })
        self._candidate_picks.append({
            "turn": agent_data.assistant_turns,
            "entry_id": cand["entry_id"],
            "chosen_idx": idx,
            "sampled_logp": float(sampled_logp),
        })


