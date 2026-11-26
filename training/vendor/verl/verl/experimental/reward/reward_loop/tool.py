# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tool Reward Loop Manager for VLM multi-turn tool training.

This is an async adapter for the experimental reward loop framework.
Supports dataset-driven reward configuration:
- reward_fn: List of scoring functions used for training reward
- unused_reward_fn: List of scoring functions used for metrics only (not reward)

Scoring functions available:
- f1_score: F1 score for QA
- em_score: Exact match score
- em_score_mcq: Exact match for multiple choice
- llm_score: LLM judge score
- format_score: Format validation score
"""

import logging
import os

import openai
from omegaconf import DictConfig
from transformers import AutoTokenizer

from verl import DataProto
from verl.experimental.reward.reward_loop import register
from verl.experimental.reward.reward_loop.base import RewardLoopManagerBase
from verl.utils.reward_score.format_check import _validate_format_from_response
from verl.utils.reward_score.tool import (
    compute_score_fns,
    configure_judge_llm_semaphore,
    convert_hf_messages_to_openai,
    judge_base_url,
)


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("tool")
class ToolRewardLoopManager(RewardLoopManagerBase):
    """Async reward loop manager for VLM multi-turn tool training.

    Reads reward_fn and unused_reward_fn from dataset configuration to compute
    training rewards and evaluation metrics.
    """

    def __init__(
        self,
        config: DictConfig,
        tokenizer: AutoTokenizer,
        compute_score=None,
        reward_router_address=None,
        reward_model_tokenizer=None,
    ):
        super().__init__(config, tokenizer)
        # Note: reward_router_address and reward_model_tokenizer are unused
        # but required by RewardManagerWorker interface
        self.compute_score = compute_score_fns

        # Get reward config from config
        reward_config = getattr(config, "reward_model", config)
        reward_kwargs = getattr(reward_config, "reward_kwargs", {})

        # Get val_reward_kwargs, fall back to reward_kwargs if not specified (same as main_ppo.py)
        val_reward_kwargs = getattr(reward_config, "val_reward_kwargs", None)
        if val_reward_kwargs is None:
            val_reward_kwargs = reward_kwargs

        # Convert OmegaConf to dict if needed
        if hasattr(reward_kwargs, "items"):
            reward_kwargs = dict(reward_kwargs)
        if hasattr(val_reward_kwargs, "items"):
            val_reward_kwargs = dict(val_reward_kwargs)

        self.reward_fn_key = reward_kwargs.get("reward_fn_key", "data_source")
        self.max_turns = reward_kwargs.get("max_turns", 10)
        self.is_val = reward_kwargs.get("is_val", False)
        self.log_num_round = reward_kwargs.get("log_num_round", False)
        self.format_score = reward_kwargs.get("format_score", 0.5)
        self.val_format_score = val_reward_kwargs.get("format_score", self.format_score)
        # Add the action-faithfulness bonus to valid formatted responses.
        self.faithful_score = reward_kwargs.get("faithful_score", 0.0)
        self.val_faithful_score = val_reward_kwargs.get("faithful_score", self.faithful_score)
        self.candidates_path = reward_kwargs.get("candidates_path", None)
        self.reasoning_library_path = reward_kwargs.get("reasoning_library_path", None)

        # Initialize TRAINING LLM judge clients
        self.train_clients, self.train_llm_judge_config = self._init_llm_judge_clients(reward_kwargs, "TRAIN")

        # Initialize VALIDATION LLM judge clients
        self.val_clients, self.val_llm_judge_config = self._init_llm_judge_clients(val_reward_kwargs, "VAL")

        # LLM judge success rate threshold (0.0-1.0, crash if below)
        # Set to 0 to disable the check
        # Note: For async reward loop, check should happen at batch level (caller's responsibility)
        self.judge_llm_success_threshold = reward_kwargs.get("judge_llm_success_threshold", 0.95)

        # Configure semaphore for rate limiting LLM judge API calls
        # Use the max of train and val concurrency limits
        train_concurrency = reward_kwargs.get("llm_judge_concurrency_limit", 0)
        val_concurrency = val_reward_kwargs.get("llm_judge_concurrency_limit", 0)
        llm_judge_concurrency_limit = max(train_concurrency, val_concurrency)
        if llm_judge_concurrency_limit > 0:
            configure_judge_llm_semaphore(llm_judge_concurrency_limit)
            logger.info(f"Configured LLM judge semaphore with limit={llm_judge_concurrency_limit}")

    def _init_llm_judge_clients(self, kwargs: dict, mode: str):
        """Initialize LLM judge clients for training or validation.

        Args:
            kwargs: reward_kwargs or val_reward_kwargs dict
            mode: "TRAIN" or "VAL" for logging

        Returns:
            tuple: (clients list, llm_judge_config dict or None)
        """
        llm_judge_model = kwargs.get("llm_judge_model")
        llm_judge_urls = kwargs.get("llm_judge_urls", [])
        llm_judge_temperature = kwargs.get("llm_judge_temperature", 0.0)
        llm_judge_max_tokens = kwargs.get("llm_judge_max_tokens", 8192)
        llm_judge_timeout = kwargs.get("llm_judge_timeout", 120)
        llm_judge_is_vision_model = kwargs.get("llm_judge_is_vision_model", True)
        llm_judge_enable_thinking = kwargs.get("llm_judge_enable_thinking", False)
        # Pluggable LLM judge backend: 'sglang' (default), 'vllm', or 'openai'
        llm_judge_backend = kwargs.get("llm_judge_backend", "sglang")
        if llm_judge_backend not in {"openai", "sglang", "vllm"}:
            raise ValueError(
                f"[{mode}] Unsupported llm_judge_backend='{llm_judge_backend}'. "
                f"Must be one of {{'openai', 'sglang', 'vllm'}}."
            )

        logger.info(f"[{mode}] llm_judge_model={llm_judge_model}")
        print(f"[ToolRewardLoopManager] [{mode}] llm_judge_model={llm_judge_model}")

        clients = []
        llm_judge_config = None

        if llm_judge_model:
            if llm_judge_backend == "openai":
                # OpenAI API (e.g. GPT-4o)
                llm_judge_api_key = os.getenv("OPENAI_API_KEY") or kwargs.get("llm_judge_api_key")
                clients = [
                    openai.OpenAI(
                        api_key=llm_judge_api_key,
                        base_url="https://api.openai.com/v1",
                        max_retries=int(os.environ.get("SSR_JUDGE_MAX_RETRIES", "30")),
                    )
                ]
                logger.info(f"[{mode}] Using OpenAI for {llm_judge_model}")
                print(f"[ToolRewardLoopManager] [{mode}] Using OpenAI for {llm_judge_model}")

            else:
                # 'sglang' or 'vllm' -> OpenAI-compatible server(s) (requires URLs)
                if not llm_judge_urls:
                    raise ValueError(
                        f"[{mode}] Backend '{llm_judge_backend}' requires llm_judge_urls.\n"
                        f"Example: +reward_model.reward_kwargs.llm_judge_urls=['127.0.0.1:31001']"
                    )

                llm_judge_api_key = kwargs.get("llm_judge_api_key", "token-abc123")
                clients = [
                    openai.OpenAI(api_key=llm_judge_api_key, base_url=judge_base_url(url), max_retries=int(os.environ.get("SSR_JUDGE_MAX_RETRIES", "30")))
                    for url in llm_judge_urls
                ]
                logger.info(
                    f"[{mode}] Using {llm_judge_backend} for {llm_judge_model} with {len(llm_judge_urls)} server(s)"
                )
                print(f"[ToolRewardLoopManager] [{mode}] Using {llm_judge_backend} at {llm_judge_urls}")

            llm_judge_config = {
                "model": llm_judge_model,
                "backend": llm_judge_backend,
                "temperature": llm_judge_temperature,
                "max_tokens": llm_judge_max_tokens,
                "timeout": llm_judge_timeout,
                "is_vision_model": llm_judge_is_vision_model,
                "enable_thinking": llm_judge_enable_thinking,
            }

        return clients, llm_judge_config

    async def run_single(self, data: DataProto) -> dict:
        """Process a single data item asynchronously.

        Args:
            data: DataProto containing a single batch item

        Returns:
            dict with reward_score and reward_extra_info
        """
        assert len(data) == 1, "Only support single data item"
        data_item = data[0]

        try:
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            response_ids = data_item.batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # Decode response asynchronously
            valid_response_str = await self.loop.run_in_executor(
                None, lambda: self.tokenizer.decode(valid_response_ids)
            )

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            reward_fn_names = data_item.non_tensor_batch["reward_model"]["reward_fn"]
            unused_reward_fn_names = data_item.non_tensor_batch["reward_model"]["unused_reward_fn"]


            raw_prompt = data_item.non_tensor_batch.get("raw_prompt")
            multi_modal_inputs = data_item.non_tensor_batch.get("multi_modal_inputs", None)
            multi_modal_data = data_item.non_tensor_batch.get("multi_modal_data", None)

            # Convert HF format messages to OpenAI format for LLM judge API
            # HF format: {"type": "image"} with separate PIL images
            # OpenAI format: {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
            if raw_prompt is not None and multi_modal_data is not None:
                images = multi_modal_data.get("image", [])
                # `images` is a numpy object array of PIL images for multi-image
                # samples; `if images:` then raises "truth value of an array with
                # more than one element is ambiguous" (only single-image samples'
                # 1-elem bool resolves), so every multi-image reward fell into the
                # except handler → zero reward. Test length, not truthiness. 
                if images is not None and len(images) > 0:
                    raw_prompt = convert_hf_messages_to_openai(raw_prompt, images)

            score = {}

            # Determine if this is a validation batch and select appropriate clients/config
            # After DataProto[0] indexing, __is_validate__ is np.bool_ scalar
            is_validate = bool(data_item.non_tensor_batch.get("__is_validate__", False))
            if is_validate:
                clients = self.val_clients
                llm_config = self.val_llm_judge_config
                format_score = self.val_format_score
                faithful_score = self.val_faithful_score
            else:
                clients = self.train_clients
                llm_config = self.train_llm_judge_config
                format_score = self.format_score
                faithful_score = self.faithful_score

            # Common kwargs for scoring functions
            common_kwargs = dict(
                clients=clients,
                llm_config=llm_config,
                raw_prompt=raw_prompt,
                multi_modal_inputs=multi_modal_inputs,
                multi_modal_data=multi_modal_data,
                max_turns=self.max_turns,
                eos_token=self.tokenizer.eos_token,
                data_non_tensor_batch=data_item.non_tensor_batch,
                is_val=is_validate,
                format_score=format_score,
                faithful_score=faithful_score,
                candidates_path=self.candidates_path,
                reasoning_library_path=self.reasoning_library_path,
            )

            # Compute is_valid_format for format_score reward
            is_valid_format = _validate_format_from_response(valid_response_str)
            common_kwargs['is_valid_format'] = is_valid_format

            # Compute reward scores
            total_score = 0.0
            for name in reward_fn_names:
                if name not in compute_score_fns:
                    logger.warning(f"Unknown reward_fn: {name}, skipping")
                    continue
                # Run scoring in executor to avoid blocking
                s = await self.loop.run_in_executor(
                    None,
                    lambda n=name: compute_score_fns[n](valid_response_str, ground_truth, **common_kwargs)
                )
                score[name] = s
                total_score += s

            if len(reward_fn_names) > 0:
                score["score"] = total_score

            # Compute unused reward metrics (logged but not used for training)
            for name in unused_reward_fn_names:
                if name in score:
                    continue
                if name not in compute_score_fns:
                    logger.warning(f"Unknown unused_reward_fn: {name}, skipping")
                    continue
                # Run scoring in executor to avoid blocking
                s = await self.loop.run_in_executor(
                    None,
                    lambda n=name: compute_score_fns[n](valid_response_str, ground_truth, **common_kwargs)
                )
                score[name] = s

            # Log number of turns if enabled
            if self.log_num_round:
                score["num_round"] = valid_response_str.count("<|im_start|>assistant")

            # Build reward_extra_info
            reward_extra_info = {}
            for key, value in score.items():
                reward_extra_info[key] = value

            # Emit per-sample answer, format, and tool-use metrics for batch aggregation.
            # Metrics collection must not change rewards or interrupt scoring.
            try:
                nt = data_item.non_tensor_batch
                tr = nt.get("tool_rewards")
                ts = nt.get("tool_stats")
                n_tool = (len(tr) if tr is not None else (len(ts) if ts is not None else 0))
                _answered = "<answer>" in valid_response_str
                reward_extra_info["answered"] = 1.0 if (valid_response_str and _answered) else 0.0
                reward_extra_info["format_valid"] = 1.0 if is_valid_format else 0.0
                reward_extra_info["num_tool_calls"] = float(n_tool)
                reward_extra_info["used_any_tool"] = 1.0 if n_tool > 0 else 0.0
                reward_extra_info["tool_error_model_caused"] = 1.0 if (tr is not None and any(r < 0 for r in tr)) else 0.0
                reward_extra_info["reward_zero"] = 1.0 if score.get("score", 0.0) <= 0.0 else 0.0
                # Mark service failures for exclusion from the policy loss and GRPO group
                # statistics. Judge failures are marked in the RuntimeError handler below.
                reward_extra_info["infra_error"] = (
                    1.0 if (ts is not None and any(isinstance(s, dict) and s.get("error_type") == "infra_error" for s in ts)) else 0.0
                )
            except Exception as _e:  # noqa: BLE001 — observability must not break training
                logger.debug(f"reward_info taxonomy skipped: {_e}")

            # Log action faithfulness separately from the combined format reward.
            if faithful_score > 0.0:
                try:
                    from verl.utils.reward_score.faithful_actions import faithful_diagnostics
                    d = faithful_diagnostics(
                        valid_response_str,
                        candidates_path=self.candidates_path,
                        library_path=self.reasoning_library_path,
                    )
                    reward_extra_info["unmatched_turns"] = float(d["n_unmatched"])
                    if faithful_score > 0.0:
                        reward_extra_info["faithful_all"] = 1.0 if d["all_faithful"] else 0.0
                        reward_extra_info["faithful_frac"] = d["n_faithful"] / max(d["n_turns"], 1)
                except Exception as _e:  # noqa: BLE001 — observability must not break training
                    logger.debug(f"faithful_actions metrics skipped: {_e}")

            # Get final reward
            reward = score.get("score", 0.0)

            # Note: Judge LLM stats are aggregated at batch level in AgentLoopManager.generate_sequences
            # Each worker tracks its own stats, which are collected and aggregated after batch completion

            return {"reward_score": reward, "reward_extra_info": reward_extra_info}

        except RuntimeError as e:
            # Judge or tool failures are fatal by default. When configured as non-fatal,
            # flag the sample so the trainer excludes it from the loss and group statistics.
            import os as _os
            if _os.environ.get("MARS_INFRA_FAILURE_FATAL", "1") != "0":
                # Re-raise RuntimeError (e.g., judge LLM failure) to crash training
                raise
            logger.error(f"[infra-degrade] judge/tool unreachable, neutral reward (non-fatal): {e}")
            return {"reward_score": 0.0, "reward_extra_info": {"infra_error": 1.0, "error": str(e)}}
        except Exception as e:
            import traceback
            logger.error(f"Failed to process sample: {type(e).__name__}: {str(e)}")
            logger.debug(traceback.format_exc())
            # Return zero reward on error
            return {"reward_score": 0.0, "reward_extra_info": {"error": str(e)}}
