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
"""Canonical tool and answer action vocabulary.

Each parallel reasoning decoding candidate in the library is labelled with an
``expected_actions`` list drawn from this vocabulary; the action-faithfulness
reward (:mod:`verl.utils.reward_score.faithful_actions`) checks that the action
the model actually emits after ``</thinking>`` is one of the selected candidate's
expected actions.

The three tool names MUST match the ``tool_schema.function.name`` values in
``config/tool_config/tools_train.yaml`` (image_zoom_in_tool / text_search_tool /
image_search_tool). ``answer`` is the synthetic token for a direct
``<answer>...</answer>`` turn (any of the direct-answer paths -- from image,
from general knowledge, or from gathered evidence).
"""

from __future__ import annotations

# The three real tools, plus the synthetic "answer" action (a direct <answer> turn).
ACTION_VOCAB = frozenset(
    {
        "image_zoom_in_tool",
        "text_search_tool",
        "image_search_tool",
        "answer",
    }
)

# The synthetic action emitted for a direct <answer>...</answer> turn (no tool call).
ANSWER_ACTION = "answer"
