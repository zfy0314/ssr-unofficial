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
"""SGLang engine transport for training candidate scoring."""

from __future__ import annotations

from typing import Any

from .candidate_score import PostFn


def engine_post_fn(server_manager: Any, request_id: str) -> PostFn:
    """A ``PostFn`` over the verl SGLang engine API (``AsyncLLMServerManager``).

    Ignores the ``url`` argument (the engine has no HTTP endpoint) and routes the
    teacher-forced scoring request to ``server_manager.score_input_logprobs`` with a
    sticky session keyed by ``request_id`` so the per-candidate prefills reuse the
    prefix KV cache warmed by the probe.

    """

    async def _post(url: str, payload: dict) -> Any:  # noqa: ARG001 (url unused by design)
        input_ids = payload["input_ids"]
        image_data = payload.get("image_data")
        logprob_start_len = payload["logprob_start_len"]
        result = await server_manager.score_input_logprobs(
            request_id,
            input_ids=input_ids,
            image_data=image_data,
            logprob_start_len=logprob_start_len,
        )
        return {"meta_info": {"input_token_logprobs": result}}

    return _post


