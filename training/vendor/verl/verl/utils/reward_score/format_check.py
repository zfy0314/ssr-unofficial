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
"""Format reward checks shared by the rollout loop and reward worker."""
import json
import re

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOLCALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _validate_format_from_response(response_str) -> bool:
    """Require a final answer and valid JSON tool calls in preceding turns."""
    assistant_turns = [t for t in response_str.split("<|im_start|>assistant") if t.strip()]
    if not assistant_turns:
        return False

    last_turn = assistant_turns[-1]
    end_pos = last_turn.find("<|im_end|>")
    if end_pos != -1:
        last_turn = last_turn[:end_pos]

    answer_matches = list(_ANSWER_TAG_RE.finditer(last_turn))
    if not answer_matches:
        return False
    answer_content = answer_matches[-1].group(1).strip()
    if not answer_content:
        return False

    for turn in assistant_turns[:-1]:
        end_pos = turn.find("<|im_end|>")
        if end_pos != -1:
            turn = turn[:end_pos]
        tool_calls = _TOOLCALL_RE.findall(turn)
        for tc in tool_calls:
            try:
                json.loads(tc.strip())
            except json.JSONDecodeError:
                return False
    return True
