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
import asyncio
import gc
import heapq
import logging
import os
import random
from abc import ABC, abstractmethod
from typing import Any, Optional

import hydra
import numpy as np
import ray
import torch
from cachetools import LRUCache
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict
from tensordict import TensorDict
from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.prometheus_utils import update_prometheus_config
from verl.experimental.agent_loop.utils import resolve_config_path
from verl.experimental.reward import RewardManagerWorker
from verl.protocol import DataProto
from verl.single_controller.ray.base import RayWorkerGroup
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.fs import copy_to_local
from verl.utils.model import compute_position_id_with_mask
from verl.utils.rollout_trace import (
    RolloutTraceConfig,
    rollout_trace_attr,
    rollout_trace_op,
)
from verl.utils.transferqueue_utils import tqbridge
from verl.workers.rollout.replica import TokenOutput, get_rollout_replica_class

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# multi_modal_inputs keys that depend ONLY on the image set and may therefore be shared
# across the rows of one question. Anything else is refused (see _build_multi_modal_inputs).


class AsyncLLMServerManager:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least requests load balancing
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(self, config: DictConfig, server_handles: list[ray.actor.ActorHandle], max_cache_size: int = 10000):
        """Initialize the AsyncLLMServerManager.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
            max_cache_size (int, optional): max cache size for request_id to server mapping. Defaults to 10000.
        """
        self.config = config
        self.server_handles = server_handles
        random.shuffle(self.server_handles)

        # Least requests load balancing
        self.weighted_serveres = [[0, (hash(server), server)] for server in server_handles]
        heapq.heapify(self.weighted_serveres)

        # LRU cache to map request_id to server
        self.request_id_to_server = LRUCache(maxsize=max_cache_size)
    def _choose_server(self, request_id: str) -> ray.actor.ActorHandle:
        # TODO: implement server pressure awareness load balancing
        key = request_id
        if key in self.request_id_to_server:
            return self.request_id_to_server[key]

        server = self.weighted_serveres[0][1][1]
        self.weighted_serveres[0][0] += 1
        heapq.heapreplace(self.weighted_serveres, self.weighted_serveres[0])
        self.request_id_to_server[key] = server
        return server

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput: token output
        """
        server = self._choose_server(request_id)
        output = await server.generate.remote(
            request_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
        )
        return output

    async def score_input_logprobs(
        self,
        request_id,
        *,
        input_ids: list[int],
        image_data: Optional[list[Any]] = None,
        logprob_start_len: int = 0,
    ) -> list:
        """Teacher-forced per-input-token logprobs (parallel reasoning decoding scoring).

        Routes to the same server as ``request_id``'s other calls (sticky session
        via :meth:`_choose_server`) so the candidate prefills reuse the prefix KV
        cache warmed by the probe. Returns ``meta_info["input_token_logprobs"]``.
        """
        server = self._choose_server(request_id)
        return await server.score_input_logprobs.remote(
            input_ids=input_ids,
            image_data=image_data,
            logprob_start_len=logprob_start_len,
        )


class AgentLoopMetrics(BaseModel):
    """Agent loop performance metrics."""

    # extra="allow" so per-trajectory timers beyond the two declared fields
    # (candidate_pick / candidate_probe / candidate_score from the SSR loop, and
    # per-tool tool/<name> exec timers) survive model_dump() and reach
    # _performance_metrics for aggregation. Without this Pydantic drops them.
    model_config = ConfigDict(extra="allow")

    generate_sequences: float = 0.0
    tool_calls: float = 0.0


class AgentLoopOutput(BaseModel):
    """Agent loop output."""

    prompt_ids: list[int]
    """Prompt token ids."""
    response_ids: list[int]
    """Response token ids including LLM generated token, tool response token."""
    response_mask: list[int]
    """Response mask, 1 for LLM generated token, 0 for tool response token."""
    response_logprobs: Optional[list[float]] = None
    """Log probabilities for the response tokens."""
    multi_modal_data: Optional[dict[str, Any]] = None
    """Multi-modal data for multi-modal tools."""
    reward_score: Optional[float] = None
    """Reward score for the trajectory."""
    num_turns: int = 0
    """Number of chat turns, including user, assistant, tool."""
    metrics: AgentLoopMetrics
    """Auxiliary performance metrics"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


class _InternalAgentLoopOutput(AgentLoopOutput):
    """Internal agent loop output with padded sequences."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: torch.Tensor
    """Padded prompt token ids."""
    response_ids: torch.Tensor
    """Padded response token ids."""
    input_ids: torch.Tensor
    """Padded input ids(prompt_ids + response_ids)."""
    position_ids: torch.Tensor
    """Padded position ids."""
    response_mask: torch.Tensor
    """Padded response mask."""
    attention_mask: torch.Tensor
    """Padded attention mask."""
    response_logprobs: Optional[torch.Tensor] = None
    """Padded log probabilities for the response tokens."""
    multi_modal_inputs: Optional[dict[str, torch.Tensor]] = None
    """Multi-modal inputs for processors (e.g., pixel_values, image_grid_thw)."""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


# make hydra.utils.instantiate happy
class _DummyConfig:
    def __init__(self, config: DictConfig) -> None:
        self.config = config


class AgentLoopBase(ABC):
    """An agent loop takes a input message, chat with OpenAI compatible LLM server and interact with various
    environments."""

    _class_initialized = False

    def __init__(
        self,
        trainer_config: _DummyConfig,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        """Initialize agent loop, each sample will have its own loop instance.

        Args:
            trainer_config (_DummyConfig): trainer config.
            server_manager (AsyncLLMServerManager): OpenAI compatible LLM server manager.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
            processor (AutoProcessor): Processor for process messages.
        """
        self.init_class(config=trainer_config.config, tokenizer=tokenizer, processor=processor, **kwargs)
        self.config = trainer_config.config
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.processor = processor
        self.loop = asyncio.get_running_loop()

    @classmethod
    def init_class(cls, config: DictConfig, tokenizer: AutoTokenizer, processor: AutoProcessor, **kwargs):
        """This is used to do heavy initialization work that should shared across all instances. It's only called once.

        Args:
            config (DictConfig): trainer config.
            tokenizer (AutoTokenizer): Tokenizer for tokenize messages.
            processor (AutoProcessor): Processor for process multi_modal data.
            **kwargs: extra kwargs from config file passed in by `hydra.utils.instantiate`.
        """
        if cls._class_initialized:
            return
        cls._class_initialized = True

    @abstractmethod
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        """Run agent loop to interact with LLM server and environment.

        Args:
            sampling_params (Dict[str, Any]): LLM sampling params.
            **kwargs: dataset fields from `verl.utils.dataset.RLHFDataset`.

        Returns:
            AgentLoopOutput: Agent loop output.
        """
        raise NotImplementedError


"""Agent loop registry: key is agent_name, value is a dict of agent loop config
used by hydra.utils.instantiate to initialize agent loop instance.

https://hydra.cc/docs/advanced/instantiate_objects/overview/
"""
_agent_loop_registry: dict[str, dict] = {}


def register(agent_name: str):
    """Register agent loop class."""

    def decorator(subclass: type[AgentLoopBase]) -> type[AgentLoopBase]:
        fqdn = f"{subclass.__module__}.{subclass.__qualname__}"
        _agent_loop_registry[agent_name] = {"_target_": fqdn}
        return subclass

    return decorator


class AgentLoopWorkerBase:
    """Agent loop worker takes a batch of messages and run each message in an agent loop."""

    def __init__(
        self,
        config: DictConfig,
        server_handles: list[ray.actor.ActorHandle],
        reward_router_address: str = None,
    ):
        """Initialize agent loop manager.

        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
        """
        self.config = config

        # for recipe to change
        if not hasattr(self, "server_manager"):
            self.server_manager = AsyncLLMServerManager(config, server_handles)

        self.reward_router_address = reward_router_address

        model_path = config.actor_rollout_ref.model.path
        self.model_name = "/".join(model_path.split("/")[-2:])
        local_path = copy_to_local(config.actor_rollout_ref.model.path)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=True)
        self.processor = hf_processor(local_path, trust_remote_code=True)

        agent_loop_config_path = config.actor_rollout_ref.rollout.agent.agent_loop_config_path
        if agent_loop_config_path:
            resolved_path = resolve_config_path(agent_loop_config_path)
            agent_loop_configs = OmegaConf.load(resolved_path)
            for agent_loop_config in agent_loop_configs:
                _agent_loop_registry[agent_loop_config.name] = agent_loop_config
        if self.config.actor_rollout_ref.model.get("custom_chat_template", None) is not None:
            if self.processor is not None:
                self.processor.chat_template = self.config.actor_rollout_ref.model.custom_chat_template
            self.tokenizer.chat_template = self.config.actor_rollout_ref.model.custom_chat_template

        self.reward_manager_worker = RewardManagerWorker.options(
            scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            ),
        ).remote(self.config, self.reward_router_address)

        trace_config = self.config.actor_rollout_ref.rollout.get("trace", {})
        RolloutTraceConfig.init(
            self.config.trainer.project_name,
            self.config.trainer.experiment_name,
            trace_config.get("backend"),
            trace_config.get("token2text", False),
        )

    def ssr_rng_state(self, state=None):
        from ssr_mars.distributed import capture_rng, restore_rng
        if state is not None:
            restore_rng(state)
        return capture_rng()

    @tqbridge()
    async def generate_sequences(self, batch: DataProto) -> DataProto:
        """Generate sequences from agent loop.

        Args:
            batch (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
            - prompts: [bsz, prompt_length], prompt token ids from dataset.
            - responses: [bsz, response_length], output token ids include response tokens
              from LLM generation and observation tokens from tool_calls.
            - response_mask: [bsz, response_length], 1 for LLM generated tokens, 0 for observation/padding tokens.
            - input_ids: [bsz, prompt_length + response_length], whole sequence token ids, including prompt tokens
              and response tokens.
            - attention_mask: [bsz, prompt_length + response_length], 0 for padding tokens, 1 for other tokens.
            - position_ids: [bsz, prompt_length + response_length], incremental position ids.

            For multi-turn conversations:
            responses:     |<- LLM generation ->|<- tool_calls ->|<- LLM generation ->|<- padding ->|
            response_mask: | 1, 1, 1, ..., 1, 1 | 0, 0, .., 0, 0 | 1, 1, 1, ..., 1, 1 | 0, 0, ..., 0|
        """
        config = self.config.actor_rollout_ref.rollout
        is_validate = batch.meta_info.get("validate", False)

        # Check do_sample for greedy vs sampling mode
        if is_validate:
            do_sample = config.val_kwargs.do_sample
        else:
            do_sample = config.do_sample

        # Seed handling:
        # - Training + seed: per-rollout variation (seed + rollout_n) for reproducibility + diversity
        # - Validation + seed: exact seed for all items (fully deterministic)
        # - No seed: random exploration
        base_seed = None

        if not do_sample:
            # Greedy decoding: deterministic temp/top_p/top_k, no seed needed
            if is_validate:
                sampling_params = dict(
                    temperature=0,
                    top_p=1.0,
                    top_k=-1,
                    repetition_penalty=OmegaConf.select(config.val_kwargs, "repetition_penalty", default=1.0),
                    presence_penalty=OmegaConf.select(config.val_kwargs, "presence_penalty", default=0.0),
                    logprobs=config.calculate_log_probs,
                )
            else:
                sampling_params = dict(
                    temperature=0,
                    top_p=1.0,
                    top_k=-1,
                    repetition_penalty=config.repetition_penalty,
                    presence_penalty=config.presence_penalty,
                    logprobs=config.calculate_log_probs,
                )
        elif is_validate:
            # Validation with sampling: use seed for reproducibility
            sampling_params = dict(
                temperature=config.val_kwargs.temperature,
                top_p=config.val_kwargs.top_p,
                top_k=config.val_kwargs.top_k,
                repetition_penalty=OmegaConf.select(config.val_kwargs, "repetition_penalty", default=1.0),
                presence_penalty=OmegaConf.select(config.val_kwargs, "presence_penalty", default=0.0),
                logprobs=config.calculate_log_probs,
            )
            # Use exact seed for validation (reproducibility)
            base_seed = OmegaConf.select(config.val_kwargs, "seed")
            # Validate: seed with n > 1 is pointless (all rollouts would be identical)
            val_n = OmegaConf.select(config.val_kwargs, "n") or 1
            if base_seed is not None and val_n > 1:
                raise ValueError(
                    f"val_kwargs.seed={base_seed} with val_kwargs.n={val_n} is invalid. "
                    f"When seed is set, all {val_n} rollouts would be identical. "
                    f"Either remove seed (for diverse rollouts) or set n=1 (for reproducibility)."
                )
        else:
            # Training with sampling: seed enables reproducible-but-diverse rollouts
            sampling_params = dict(
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                presence_penalty=config.presence_penalty,
                logprobs=config.calculate_log_probs,
            )
            # Training seed: per-rollout variation for diversity + reproducibility
            # Formula: base_seed + rollout_n (applied in the loop below)
            # - Different rollouts of same sample get different seeds (diversity for GRPO)
            # - Same sample + rollout_n always gets same seed across runs (reproducibility)
            base_seed = OmegaConf.select(config, "seed")

        # Log actual sampling params being used (only once per batch)
        # Using print to ensure visibility regardless of logger level
        print(f"[AgentLoop] Actual sampling_params used (is_validate={is_validate}, do_sample={do_sample}): {sampling_params}")

        # Use the configured SSR agent when the dataset supplies no override.
        if "agent_name" not in batch.non_tensor_batch:
            default_agent_loop = config.agent.default_agent_loop
            batch.non_tensor_batch["agent_name"] = np.array([default_agent_loop] * len(batch), dtype=object)

        if "index" in batch.non_tensor_batch:
            index = batch.non_tensor_batch["index"]
        else:
            index = np.arange(len(batch))

        trajectory_info = await get_trajectory_info(
            batch.meta_info.get("global_steps", -1), index.tolist(), batch.meta_info.get("validate", False)
        )

        tasks = []
        for i in range(len(batch)):
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            if self.config.get("ssr"):
                import copy
                tools = copy.deepcopy(kwargs.get("tools_kwargs") or {})
                create = tools.setdefault("text_search_tool", {}).setdefault("create_kwargs", {})
                uid = kwargs.get("uid") or str(trajectory_info[i])
                create["dedup_scope"] = f'{batch.meta_info.get("global_steps", 0)}:{is_validate}:{uid}'
                kwargs["tools_kwargs"] = tools
            # Also pass input_ids and attention_mask from tensor batch (pre-computed by dataset with tools)
            if batch.batch is not None and "input_ids" in batch.batch.keys():
                kwargs["input_ids"] = batch.batch["input_ids"][i]
            if batch.batch is not None and "attention_mask" in batch.batch.keys():
                kwargs["attention_mask"] = batch.batch["attention_mask"][i]

            # Seed handling:
            # - Validation + seed: same seed for all items (fully deterministic, n=1 enforced)
            # - Training + seed: seed + rollout_n per item (reproducible but diverse for GRPO)
            # - No seed: random exploration
            if base_seed is not None:
                item_sampling_params = sampling_params.copy()
                if is_validate:
                    # Validation: same seed for all (deterministic evaluation)
                    item_sampling_params["seed"] = base_seed
                else:
                    # Training: per-rollout seed variation (reproducible + diverse)
                    # Formula: base_seed + rollout_n
                    rollout_n = trajectory_info[i]["rollout_n"]
                    item_sampling_params["seed"] = base_seed + rollout_n
            else:
                item_sampling_params = sampling_params

            tasks.append(
                asyncio.create_task(
                    self._run_agent_loop(item_sampling_params, trajectory_info[i], **kwargs)
                )
            )
        outputs = await asyncio.gather(*tasks)


        output = self._postprocess(outputs)

        # Collect judge LLM stats from this worker's reward manager (reset counters for next batch)
        judge_stats = await self.reward_manager_worker.get_and_reset_judge_stats.remote()
        output.meta_info["judge_llm_stats"] = judge_stats

        # Release intermediate multimodal tensors and return unused allocator arenas to
        # the OS when supported. Keep the postprocessed output intact for reward scoring.
        try:
            del outputs, tasks
            gc.collect()
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:  # noqa: BLE001 — non-glibc / no malloc_trim: gc.collect() still ran
                pass
        except Exception:  # noqa: BLE001 — hygiene must never break the rollout
            pass

        return output

    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        trajectory: dict[str, Any],
        *,
        agent_name: str,
        **kwargs,
    ) -> _InternalAgentLoopOutput:
        with rollout_trace_attr(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=trajectory["rollout_n"],
            validate=trajectory["validate"],
            name="agent_loop",
        ):
            assert agent_name in _agent_loop_registry, (
                f"Agent loop {agent_name} not registered, registered agent loops: {_agent_loop_registry.keys()}"
            )

            agent_loop_config = _agent_loop_registry[agent_name]
            agent_loop = hydra.utils.instantiate(
                config=agent_loop_config,
                trainer_config=_DummyConfig(config=self.config),
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
                processor=self.processor,
            )
            # Pass validate flag to agent loop for selecting train/val tools
            kwargs["validate"] = trajectory["validate"]
            output: AgentLoopOutput = await agent_loop.run(sampling_params, **kwargs)
            return await self._finalize_agent_loop_output(output, trajectory, kwargs)

    async def _build_multi_modal_inputs(
        self,
        input_ids: torch.Tensor,
        images: Optional[list],
    ) -> dict:
        """Process one row's images without blocking other rollout coroutines."""
        def _decode_and_process():
            text = self.tokenizer.decode(input_ids.squeeze(0), skip_special_tokens=True)
            return self.processor(text=[text], images=images, return_tensors="pt")

        built = await asyncio.get_running_loop().run_in_executor(None, _decode_and_process)
        built.pop("input_ids", None)
        built.pop("attention_mask", None)
        # dict(...) so np.array() keeps the values, not just the BatchFeature keys.
        built = dict(built)
        return built

    async def _finalize_agent_loop_output(
        self,
        output: AgentLoopOutput,
        trajectory: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> _InternalAgentLoopOutput:
        """Pad one rollout into a batch-ready row and compute its reward."""
        # Some AgentLoop may have already computed the reward score, e.g SWE-agent.

        # NOTE: consistent with batch version of generate_sequences in vllm_rollout_spmd.py
        # prompt_ids: left padded with zeros (e.g., [0,0,0,0,1,2,3,4])
        # response_ids: right padded with zeros (e.g., [5,6,7,8,0,0,0,0])
        # input_ids: concatenation of prompt + response
        # Mask:
        # For example, if the prompt is [1,2,3,4] and the response is [5,6,7,(tool start)8,9(tool end),10,11,12]
        # - prompt_attention_mask: 0s for padding, 1s for tokens
        #   e.g., [0,0,0,0,1,1,1,1]
        # - response_attention_mask: 0s for padding, 1s for tokens
        #   e.g., [1,1,1,1,1,1,1,1,1,1,1,0,0,0,0]
        # attention_mask: concatenation of prompt_attention_mask and response_attention_mask
        #   e.g., [0,0,0,0,1,1,1,1(prompt),1,1,1,1,1,1,1,1,1,1,1,0,0,0,0(response)]
        # - response_mask: 1s for LLM generated tokens, 0 for tool response/padding tokens
        #   e.g., [1,1,1,1,1,1,1,(tool start),0,0(tool end),1,1,0,0,0,0]
        # - position_ids: sequential positions for tokens, starting at 0
        #   e.g., [0,0,0,0,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0,0,0,0]

        self.tokenizer.padding_side = "left"
        prompt_output = self.tokenizer.pad(
            {"input_ids": output.prompt_ids},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.prompt_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        if prompt_output["input_ids"].dim() == 1:
            prompt_output["input_ids"] = prompt_output["input_ids"].unsqueeze(0)
            prompt_output["attention_mask"] = prompt_output["attention_mask"].unsqueeze(0)

        self.tokenizer.padding_side = "right"
        response_output = self.tokenizer.pad(
            {"input_ids": output.response_ids},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        if response_output["input_ids"].dim() == 1:
            response_output["input_ids"] = response_output["input_ids"].unsqueeze(0)
            response_output["attention_mask"] = response_output["attention_mask"].unsqueeze(0)

        response_mask_output = self.tokenizer.pad(
            {"input_ids": output.response_mask},
            padding="max_length",
            max_length=self.config.actor_rollout_ref.rollout.response_length,
            return_tensors="pt",
            return_attention_mask=False,
        )
        if response_mask_output["input_ids"].dim() == 1:
            response_mask_output["input_ids"] = response_mask_output["input_ids"].unsqueeze(0)

        response_logprobs = None
        if output.response_logprobs is not None:
            pad_size = self.config.actor_rollout_ref.rollout.response_length - len(output.response_logprobs)
            response_logprobs = torch.tensor(output.response_logprobs + [0.0] * pad_size).unsqueeze(0)

        response_mask = response_mask_output["input_ids"] * response_output["attention_mask"]
        attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)

        # Handle multi-modal inputs and position_ids calculation
        # Support both Qwen2VL and Qwen3VL for multi-modal processing
        multi_modal_inputs = None
        if (
            self.processor is not None
            and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__
        ):
            processor_name = self.processor.__class__.__name__
            tokenizer_path = getattr(self.tokenizer, 'name_or_path', '') or ''

            if "Qwen3VLProcessor" in processor_name:
                from verl.models.transformers.qwen3_vl import get_rope_index
            elif "qwen3" in tokenizer_path.lower() or "Qwen3" in tokenizer_path:
                # Qwen3 model detected but Qwen3VLProcessor not available
                raise RuntimeError(
                    f"Qwen3-VL model detected (tokenizer path: {tokenizer_path}) but Qwen3VLProcessor "
                    f"not found (got {processor_name}). Please upgrade transformers to 4.57+ to properly "
                    f"support Qwen3-VL, or the model may silently use incorrect rope indexing."
                )
            else:
                # Qwen2-VL model
                from verl.models.transformers.qwen2_vl import get_rope_index

            images = getattr(output, "multi_modal_data", {}).get("image", None)
            multi_modal_inputs = await self._build_multi_modal_inputs(input_ids, images)

            image_grid_thw = multi_modal_inputs.get("image_grid_thw")
            video_grid_thw = multi_modal_inputs.get("video_grid_thw")
            second_per_grid_ts = multi_modal_inputs.get("second_per_grid_ts")

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids.squeeze(0),
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask.squeeze(0),
            ).unsqueeze(0)  # (1, 3, seq_len)

            valid_mask = attention_mask[0].bool()
            text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            text_position_ids = text_position_ids.unsqueeze(0)
            position_ids = torch.cat((text_position_ids, vision_position_ids), dim=1)  # (1, 4, seq_length)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)  # (1, seq_len)
        enable_async_reward = (
            self.reward_router_address is not None and self.config.reward_model.enable_resource_pool
        ) or not self.config.reward_model.enable
        if output.reward_score is None and enable_async_reward:
            batch = TensorDict(
                {
                    "prompts": prompt_output["input_ids"],  # [1, prompt_length]
                    "responses": response_output["input_ids"],  # [1, response_length]
                    "attention_mask": attention_mask,  # [1, prompt_length + response_length]
                    "input_ids": input_ids,  # [1, prompt_length + response_length]
                    "position_ids": position_ids,
                },
                batch_size=1,
            )
            # Build non_tensor_batch from kwargs, but override multi_modal_data with loaded images
            # kwargs["multi_modal_data"] contains paths (e.g., {"image_paths": [...]})
            # output.multi_modal_data contains loaded PIL images (e.g., {"image": [PIL.Image, ...]})
            reward_kwargs = {k: v for k, v in kwargs.items() if k != "multi_modal_data"}
            non_tensor_batch = {
                **{k: np.array([v]) for k, v in reward_kwargs.items()},
                "multi_modal_data": np.array([output.multi_modal_data], dtype=object),
                "__num_turns__": np.array([output.num_turns]),
                "tool_extra_fields": np.array([output.extra_fields], dtype=object),
                "__is_validate__": np.array([trajectory["validate"]]),  # Pass validation flag to reward manager
                # Unpack tool fields for format_score (matches _postprocess output structure)
                "tool_rewards": np.array([output.extra_fields.get("tool_rewards", [])], dtype=object),
                "tool_stats": np.array([output.extra_fields.get("tool_stats", [])], dtype=object),
                "is_valid_format": np.array([output.extra_fields.get("is_valid_format", True)]),
            }

            data = DataProto(
                batch=batch,
                non_tensor_batch=non_tensor_batch,
            )
            result = await self.reward_manager_worker.compute_score.remote(data)
            output.reward_score = result["reward_score"]
            output.extra_fields["reward_extra_info"] = result["reward_extra_info"]

        # Preserve non_tensor_batch fields needed for reward computation
        # These fields are required by ToolRewardManager for computing metrics
        if "raw_prompt" in kwargs:
            output.extra_fields["raw_prompt"] = kwargs["raw_prompt"]
        if "reward_model" in kwargs:
            output.extra_fields["reward_model"] = kwargs["reward_model"]
        # Use loaded images from output.multi_modal_data (not kwargs which has paths)
        if output.multi_modal_data:
            output.extra_fields["multi_modal_data"] = output.multi_modal_data

        return _InternalAgentLoopOutput(
            prompt_ids=prompt_output["input_ids"],
            response_ids=response_output["input_ids"],
            input_ids=input_ids,
            position_ids=position_ids,
            response_mask=response_mask,
            attention_mask=attention_mask,
            response_logprobs=response_logprobs,
            multi_modal_inputs=multi_modal_inputs,
            multi_modal_data=output.multi_modal_data,
            reward_score=output.reward_score,
            num_turns=output.num_turns,
            metrics=output.metrics,
            extra_fields=output.extra_fields,
        )


    def _postprocess(self, inputs: list[_InternalAgentLoopOutput]) -> DataProto:
        """Process the padded outputs from _run_agent_loop and combine them into a batch."""
        # Convert lists back to tensors and stack them to create a batch.
        prompt_ids = torch.cat([input.prompt_ids for input in inputs], dim=0)
        response_ids = torch.cat([input.response_ids for input in inputs], dim=0)
        response_mask = torch.cat([input.response_mask for input in inputs], dim=0)
        attention_mask = torch.cat([input.attention_mask for input in inputs], dim=0)
        input_ids = torch.cat([input.input_ids for input in inputs], dim=0)
        position_ids = torch.cat([input.position_ids for input in inputs], dim=0)
        optional_outputs = {}
        if inputs[0].response_logprobs is not None:
            optional_outputs["rollout_log_probs"] = torch.cat([input.response_logprobs for input in inputs], dim=0)

        batch = TensorDict(
            {
                "prompts": prompt_ids,  # [bsz, prompt_length]
                "responses": response_ids,  # [bsz, response_length]
                "response_mask": response_mask,  # [bsz, response_length]
                "input_ids": input_ids,  # [bsz, prompt_length + response_length]
                "attention_mask": attention_mask,  # [bsz, prompt_length + response_length]
                # position_ids: [bsz, 3, prompt_length + response_length] or [bsz, prompt_length + response_length]
                "position_ids": position_ids,
                **optional_outputs,
            },
            batch_size=len(inputs),
        )

        scores = [input.reward_score for input in inputs]
        if all(score is not None for score in scores):
            prompt_length = prompt_ids.size(1)
            response_length = attention_mask[:, prompt_length:].sum(dim=1) - 1
            rm_scores = torch.zeros_like(response_mask, dtype=torch.float32)
            rm_scores[torch.arange(response_mask.size(0)), response_length] = torch.tensor(scores, dtype=torch.float32)
            batch["rm_scores"] = rm_scores

        non_tensor_batch = {
            "__num_turns__": np.array([input.num_turns for input in inputs], dtype=np.int32),
        }

        # add reward_extra_info to non_tensor_batch
        reward_extra_infos = [input.extra_fields.get("reward_extra_info", {}) for input in inputs]
        # Collect all unique keys across all reward_extra_infos (sorted for deterministic order)
        reward_extra_keys = sorted(set(key for info in reward_extra_infos for key in info.keys()))
        for key in reward_extra_keys:
            # Use .get() with None default to handle missing keys in some samples
            # Force 1D array to avoid dimension mismatch when concatenating across workers
            values = [info.get(key, None) for info in reward_extra_infos]
            arr = np.empty(len(values), dtype=object)
            arr[:] = values
            non_tensor_batch[key] = arr

        # Add multi_modal_inputs to non_tensor_batch if any samples have them
        # Force 1D array creation to avoid dimension mismatch when concatenating across workers
        # (np.array() creates 2D if all elements have same shape, 1D otherwise)
        multi_modal_inputs_list = [input.multi_modal_inputs for input in inputs]
        if any(mmi is not None for mmi in multi_modal_inputs_list):
            arr = np.empty(len(multi_modal_inputs_list), dtype=object)
            arr[:] = multi_modal_inputs_list
            non_tensor_batch["multi_modal_inputs"] = arr

        # Aggregate tool stats for easier downstream consumption
        tool_stats_list = [input.extra_fields.get("tool_stats", []) for input in inputs]
        non_tensor_batch["__tool_calls__"] = np.array([len(stats) for stats in tool_stats_list], dtype=np.int32)
        non_tensor_batch["__tool_successful__"] = np.array(
            [sum(1 for s in stats if s.get("success")) for stats in tool_stats_list], dtype=np.int32
        )
        # Force 1D array to avoid dimension mismatch (same reason as multi_modal_inputs)
        tool_stats_arr = np.empty(len(tool_stats_list), dtype=object)
        tool_stats_arr[:] = tool_stats_list
        non_tensor_batch["tool_stats"] = tool_stats_arr

        metrics = [input.metrics.model_dump() for input in inputs]
        # Collect extra fields from all inputs and convert them to np.ndarray
        extra_fields = {}
        # Use sorted() for deterministic key ordering (set iteration order depends on PYTHONHASHSEED)
        all_keys = sorted(set(key for input_item in inputs for key in input_item.extra_fields))
        for key in all_keys:
            temp_arr = np.empty(len(inputs), dtype=object)
            temp_arr[:] = [input.extra_fields.get(key) for input in inputs]
            extra_fields[key] = temp_arr

        non_tensor_batch.update(extra_fields)
        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info={"metrics": metrics, "reward_extra_keys": reward_extra_keys},
        )

    def create_transferqueue_client(self, controller_infos, storage_infos, role):
        """Create a client for data system(transfer queue)."""
        from verl.single_controller.ray.base import get_random_string
        from verl.utils.transferqueue_utils import create_transferqueue_client

        client_name = get_random_string(length=6)
        create_transferqueue_client(
            client_id=f"{role}_worker_{client_name}",
            controller_infos=controller_infos,
            storage_infos=storage_infos,
        )


@ray.remote
class AgentLoopWorker(AgentLoopWorkerBase):
    """Agent loop worker takes a batch of messages and run each message in an agent loop."""

    def __init__(
        self, config: DictConfig, server_handles: list[ray.actor.ActorHandle], reward_router_address: str = None
    ):
        """Initialize agent loop manager.
        Args:
            config (DictConfig): YAML config.
            server_handles (List[ray.actor.ActorHandle]): OpenAI compatible LLM server actor handles.
            reward_router_address (str): reward router address.
        """
        super().__init__(config, server_handles, reward_router_address)


async def get_trajectory_info(step, index, validate):
    """Get trajectory info.

    Args:
        step (int): global steps in the trainer.
        index (list): form datastore extra_info.index column.
        validate (bool): whether is a validate step.

    Returns:
        list: trajectory.
    """
    trajectory_info = []
    rollout_n = 0
    for i in range(len(index)):
        if i > 0 and index[i - 1] == index[i]:
            rollout_n += 1
        else:
            rollout_n = 0
        trajectory_info.append({"step": step, "sample_index": index[i], "rollout_n": rollout_n, "validate": validate})
    return trajectory_info


class AgentLoopManager:
    """Agent loop manager that manages a group of agent loop workers."""

    def __init__(self, config: DictConfig, worker_group: RayWorkerGroup = None, rm_wg: RayWorkerGroup = None):
        """Initialize agent loop manager.

        Args:
            config (DictConfig): trainer config.
            worker_group (RayWorkerGroup): ActorRolloutRef worker group for hybrid mode; None for standalone mode.
        """
        self.config = config
        self.worker_group = worker_group
        if self.config.reward_model.enable:
            raise ValueError("SSR uses the external judge service; reward_model.enable must be false")
        self.reward_router_address = None

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(self.config.actor_rollout_ref.rollout.name)
        if not hasattr(self, "agent_loop_workers_class"):
            self.agent_loop_workers_class = AgentLoopWorker

        self._initialize_llm_servers()
        self._init_agent_loop_workers()

        # Initially we're in sleep mode.
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.sleep()

    def _initialize_llm_servers(self):
        rollout_world_size = (
            self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
            * self.config.actor_rollout_ref.rollout.data_parallel_size
            * self.config.actor_rollout_ref.rollout.pipeline_model_parallel_size
        )
        world_size = (
            self.worker_group.world_size
            if self.worker_group
            else self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        )
        num_replicas = world_size // rollout_world_size

        rollout_config = self.config.actor_rollout_ref.rollout
        model_config = self.config.actor_rollout_ref.model
        self.rollout_replicas = [
            self.rollout_replica_class(
                replica_rank=replica_rank,
                config=rollout_config,
                model_config=model_config,
                gpus_per_node=self.config.trainer.n_gpus_per_node,
            )
            for replica_rank in range(num_replicas)
        ]
        if self.worker_group:
            self._run_all([server.init_hybrid(self.worker_group) for server in self.rollout_replicas])
        else:
            self._run_all([server.init_standalone() for server in self.rollout_replicas])
        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]

        print(f"AgentLoopManager: {self.server_addresses}")

        # Update Prometheus configuration with server addresses
        if rollout_config.prometheus.enable:
            if rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            update_prometheus_config(rollout_config.prometheus, self.server_addresses)

    def _init_agent_loop_workers(self):
        self.agent_loop_workers = []
        num_workers = self.config.actor_rollout_ref.rollout.agent.num_workers

        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        for i in range(num_workers):
            # Round-robin scheduling over the all nodes
            node_id = node_ids[i % len(node_ids)]
            self.agent_loop_workers.append(
                self.agent_loop_workers_class.options(
                    name=f"agent_loop_worker_{i}",
                    scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    ),
                ).remote(self.config, self.server_handles, self.reward_router_address)
            )


    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Split input batch and dispatch to agent loop workers.

        Args:
            prompts (DataProto): Input batch.

        Returns:
            DataProto: Output batch.
        """
        if self.config.get("ssr"):
            from ssr_mars.runtime import rpc
            rpc(self.config.ssr.run, "search", {"op": "clear"})
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.wake_up()

        chunkes = prompts.chunk(len(self.agent_loop_workers))
        outputs = ray.get([
            worker.generate_sequences.remote(chunk)
            for worker, chunk in zip(self.agent_loop_workers, chunkes, strict=True)
        ])

        # Extract per-worker stats BEFORE concat (these have different values per worker)
        metrics = [output.meta_info.pop("metrics") for output in outputs]  # List[List[Dict[str, str]]]
        judge_stats_list = [output.meta_info.pop("judge_llm_stats", {}) for output in outputs]

        output = DataProto.concat(outputs)
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.sleep()

        # calculate performance metrics
        timing = self._performance_metrics(metrics, output)

        # Aggregate judge LLM stats from all workers
        total_judge_calls = sum(s.get("judge_llm_total", 0) for s in judge_stats_list)
        total_judge_successful = sum(s.get("judge_llm_successful", 0) for s in judge_stats_list)
        aggregate_success_rate = total_judge_successful / total_judge_calls if total_judge_calls > 0 else 1.0

        aggregated_judge_stats = {
            "judge_llm_total": total_judge_calls,
            "judge_llm_successful": total_judge_successful,
            "judge_llm_success_rate": aggregate_success_rate,
        }

        # Check threshold and crash if below (only if there were judge calls)
        if total_judge_calls > 0:
            reward_kwargs = getattr(self.config.reward_model, "reward_kwargs", {})
            if hasattr(reward_kwargs, "get"):
                threshold = reward_kwargs.get("judge_llm_success_threshold", 0.95)
            else:
                threshold = getattr(reward_kwargs, "judge_llm_success_threshold", 0.95)

            if threshold > 0 and aggregate_success_rate < threshold:
                is_val = prompts.meta_info.get("validate", False)
                context = "VAL" if is_val else "TRAIN"
                error_msg = (
                    f"[JudgeLLM] [{context}] FATAL: Aggregate success rate {aggregate_success_rate:.2%} is below "
                    f"threshold {threshold:.0%} ({total_judge_successful}/{total_judge_calls} calls succeeded "
                    f"across {len(judge_stats_list)} workers). "
                    f"This indicates LLM judge API issues (timeout/rate limit/server error). "
                    f"Crashing to prevent training on incomplete reward data."
                )
                print(f"\n{'='*80}\n{error_msg}\n{'='*80}\n", flush=True)
                raise RuntimeError(error_msg)

        output.meta_info = {"timing": timing, "judge_llm_stats": aggregated_judge_stats, **outputs[0].meta_info}
        return output

    def _performance_metrics(self, metrics: list[list[dict[str, str]]], output: DataProto) -> dict[str, float]:
        timing = {}
        t_generate_sequences = np.array([metric["generate_sequences"] for chunk in metrics for metric in chunk])
        t_tool_calls = np.array([metric["tool_calls"] for chunk in metrics for metric in chunk])
        timing["agent_loop/generate_sequences/min"] = t_generate_sequences.min()
        timing["agent_loop/generate_sequences/max"] = t_generate_sequences.max()
        timing["agent_loop/generate_sequences/mean"] = t_generate_sequences.mean()
        timing["agent_loop/tool_calls/min"] = t_tool_calls.min()
        timing["agent_loop/tool_calls/max"] = t_tool_calls.max()
        timing["agent_loop/tool_calls/mean"] = t_tool_calls.mean()

        # batch sequence generation is bounded by the slowest sample
        slowest = np.argmax(t_generate_sequences + t_tool_calls)
        attention_mask = output.batch["attention_mask"][slowest]
        prompt_length = output.batch["prompts"].shape[1]
        timing["agent_loop/slowest/generate_sequences"] = t_generate_sequences[slowest]
        timing["agent_loop/slowest/tool_calls"] = t_tool_calls[slowest]
        timing["agent_loop/slowest/prompt_length"] = attention_mask[:prompt_length].sum().item()
        timing["agent_loop/slowest/response_length"] = attention_mask[prompt_length:].sum().item()

        # --- Profiling extension: surface EVERY per-trajectory timer (candidate_pick,
        # candidate_probe, candidate_score, tool/<name>, ...) accumulated into agent_data.metrics,
        # not just generate_sequences/tool_calls. For each numeric key we emit mean/max over
        # trajectories AND the batch SUM -- the SUM is the component-attribution signal (which
        # component's total wall-time across the rollout dominates), and the slowest-trajectory
        # value gives that component's cost on the true critical path. Missing key -> 0 for that
        # trajectory (a turn/tool that never fired). Numeric-valued keys only.
        flat = [m for chunk in metrics for m in chunk]
        all_keys = set()
        for m in flat:
            all_keys.update(k for k, v in m.items() if isinstance(v, (int, float)))
        for k in sorted(all_keys):
            vals = np.array([float(m.get(k, 0.0)) for m in flat])
            timing[f"agent_loop/{k}/mean"] = vals.mean()
            timing[f"agent_loop/{k}/max"] = vals.max()
            timing[f"agent_loop/{k}/sum"] = vals.sum()
            timing[f"agent_loop/slowest/{k}"] = float(flat[slowest].get(k, 0.0))

        return timing

    def wake_up(self):
        """Wake up all rollout replica instances."""
        self._run_all([replica.wake_up() for replica in self.rollout_replicas])

    def sleep(self):
        """Sleep all rollout replica instances."""
        self._run_all([replica.sleep() for replica in self.rollout_replicas])

    def _run_all(self, tasks: list[asyncio.Task]):
        async def run_all():
            await asyncio.gather(*tasks)

        asyncio.run(run_all())
