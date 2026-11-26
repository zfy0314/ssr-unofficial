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
"""Self-contained parallel reasoning decoding (reasoning-candidate) support for verl.

The reasoning-candidate policy forces the model, each turn, to pick one of N pre-tokenized
``<thinking>...</thinking>`` reasoning candidates (scored via SGLang teacher-forced
logprobs + a temperature-softmax), then free-generates the Hermes action
(``<tool_call>...</tool_call>`` or ``<answer>...</answer>``) after ``</thinking>``, and
trains that discrete choice with a candidate-level PPO objective. Toggle via
``actor_rollout_ref.rollout.parallel_reasoning_decoding.enable``.
"""

from .candidates import get_candidates, get_candidates_meta
from .candidate_ppo_override import apply_candidate_override, has_candidate_spans
from .candidate_score import probe_origin_prefix_len, score_candidates, select_candidate
from .metrics import compute_candidate_rollout_metrics
from .transports import engine_post_fn

__all__ = [
    "get_candidates",
    "get_candidates_meta",
    "score_candidates",
    "select_candidate",
    "probe_origin_prefix_len",
    "engine_post_fn",
    "apply_candidate_override",
    "has_candidate_spans",
    "compute_candidate_rollout_metrics",
]
