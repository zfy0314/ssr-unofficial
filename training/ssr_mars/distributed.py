"""Four-rank actor training with stable logical batches and persistent rollout state."""
from pathlib import Path
import json
import os
import random
import shutil


def build_config(settings, run):
    """Compose the bundled trainer configuration and set every recipe-sensitive option."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    root = Path(settings['root'])
    with initialize_config_dir(config_dir=str(root/'vendor/verl/verl/trainer/config'), version_base=None):
        cfg = compose(config_name='ppo_trainer')
    a = 'actor_rollout_ref.actor.'
    r = 'actor_rollout_ref.rollout.'
    options = {
        'algorithm.adv_estimator': 'grpo', 'algorithm.use_kl_in_reward': False,
        'algorithm.rollout_correction.bypass_mode': True,
        'data.custom_cls.path': 'pkg://verl.utils.dataset.rl_dataset_json_v2',
        'data.custom_cls.name': 'RLHFJSONDatasetV2',
        'data.train_files': settings['manifest'], 'data.val_files': settings['validation_manifest'],
        'data.train_batch_size': settings['questions'], 'data.val_batch_size': settings['validation_batch_size'],
        'data.val_max_samples': -1, 'data.seed': None,
        'data.validation_shuffle': False,
        'data.shuffle': True, 'data.dataloader_num_workers': 8,
        'data.agent_name': 'ssr_tool_agent', 'data.pseudo_inject_header': True,
        'data.pseudo_header_actions': True, 'data.reasoning_library_path': settings['library'],
        'data.max_prompt_length': 16384, 'data.max_response_length': 16384,
        'data.filter_overlong_prompts': False, 'data.truncation': 'error',
        'data.return_raw_chat': True, 'data.return_multi_modal_inputs': False,
        'data.image_key': 'image', 'data.image_patch_size': 16,
        'data.tool_config_path': settings['tool_config'],
        'data.val_tool_config_path': settings['tool_config'],
        'actor_rollout_ref.model.path': settings['actor_model'],
        'actor_rollout_ref.model.trust_remote_code': True,
        'actor_rollout_ref.model.use_remove_padding': True,
        'actor_rollout_ref.model.enable_gradient_checkpointing': True,
        'actor_rollout_ref.model.enable_activation_offload': False,
        'actor_rollout_ref.model.override_config.attn_implementation': {
            '': 'flash_attention_2', 'text_config': 'flash_attention_2', 'vision_config': settings.get('vision_attention_backend', 'flash_attention_2')},
        a+'strategy': 'fsdp', a+'freeze_vision_tower': True,
        a+'logical_world_size': 16,
        a+'fsdp_config.model_dtype': 'bfloat16', a+'fsdp_config.param_offload': False,
        a+'fsdp_config.optimizer_offload': False,
        a+'fsdp_config.mixed_precision.param_dtype': 'bf16',
        a+'fsdp_config.mixed_precision.reduce_dtype': 'fp32',
        a+'fsdp_config.mixed_precision.buffer_dtype': 'fp32',
        a+'optim.lr': settings['lr'], a+'optim.betas': [0.9, 0.999],
        a+'optim.weight_decay': 0.01, a+'optim.lr_scheduler_type': 'constant',
        a+'optim.lr_warmup_steps': 0, a+'grad_clip': 1.0,
        a+'ppo_mini_batch_size': settings['questions'], a+'ppo_epochs': 1,
        a+'ppo_micro_batch_size_per_gpu': 2, a+'use_dynamic_bsz': True,
        a+'ppo_max_token_len_per_gpu': 16384, a+'ulysses_sequence_parallel_size': 2,
        a+'use_kl_loss': False, a+'entropy_coeff': 0.0,
        a+'clip_ratio_low': 0.2, a+'clip_ratio_high': 0.28, a+'loss_agg_mode': 'token-mean',
        a+'candidate_backend_skew_refresh': True, a+'candidate_grad_scale_K': True,
        a+'use_rollout_log_probs': False,
        a+'checkpoint.save_contents': ['model', 'optimizer', 'extra', 'hf_model'],
        a+'checkpoint.load_contents': ['model', 'optimizer', 'extra'],
        r+'name': 'sglang', r+'mode': 'async', r+'tensor_model_parallel_size': 2,
        r+'n': settings['rollouts'], r+'seed': None,
        r+'temperature': 1.0, r+'top_p': 1.0, r+'top_k': -1,
        r+'presence_penalty': 1.5, r+'repetition_penalty': 1.0,
        r+'calculate_log_probs': True, r+'free_cache_engine': True,
        r+'gpu_memory_utilization': settings['rollout_mem_fraction_static'],
        r+'enforce_eager': False, r+'enable_chunked_prefill': True,
        r+'max_model_len': 32768, r+'response_length': 16384,
        r+'max_num_batched_tokens': 32768, r+'max_num_seqs': 32,
        r+'log_prob_micro_batch_size_per_gpu': 32,
        r+'log_prob_max_token_len_per_gpu': 32768,
        r+'engine_kwargs.sglang.attention_backend': 'fa3',
        r+'engine_kwargs.sglang.mm_attention_backend': 'fa3',
        r+'engine_kwargs.sglang.enable_deterministic_inference': True,
        r+'engine_kwargs.sglang.disable_radix_cache': False,
        r+'agent.num_workers': 64, r+'agent.default_agent_loop': 'ssr_tool_agent',
        r+'multi_turn.enable': True, r+'multi_turn.max_assistant_turns': 10,
        r+'multi_turn.max_parallel_calls': 1, r+'multi_turn.max_tool_response_length': 8192,
        r+'multi_turn.tool_response_truncate_side': 'middle',
        r+'multi_turn.tool_config_path': settings['tool_config'],
        r+'multi_turn.val_tool_config_path': settings['tool_config'],
        r+'parallel_reasoning_decoding.enable': True, r+'parallel_reasoning_decoding.temperature': 1.0,
        r+'parallel_reasoning_decoding.candidates_path': str(Path(run)/'candidates.json'),
        r+'parallel_reasoning_decoding.library_path': settings['library'],
        r+'parallel_reasoning_decoding.inject_pseudo_header': False,
        r+'val_kwargs.n': 1, r+'val_kwargs.do_sample': True,
        r+'val_kwargs.temperature': 0.7, r+'val_kwargs.top_p': 0.8, r+'val_kwargs.top_k': 20,
        r+'val_kwargs.seed': 3407, r+'val_kwargs.presence_penalty': 1.5,
        r+'val_kwargs.repetition_penalty': 1.0,
        'reward_model.reward_manager': 'tool', 'reward_model.launch_reward_fn_async': True,
        'reward_model.reward_kwargs.format_score': 0.4,
        'reward_model.reward_kwargs.faithful_score': 0.1,
        'reward_model.reward_kwargs.candidates_path': str(Path(run)/'candidates.json'),
        'reward_model.reward_kwargs.llm_judge_model': 'Qwen3-VL-32B-Instruct',
        'reward_model.reward_kwargs.llm_judge_urls': [settings['judge_url']],
        'reward_model.reward_kwargs.llm_judge_timeout': 300,
        'reward_model.reward_kwargs.llm_judge_concurrency_limit': 4,
        'reward_model.reward_kwargs.judge_llm_success_threshold': 0.95,
        'reward_model.val_reward_kwargs': None,
        'trainer.nnodes': 1, 'trainer.n_gpus_per_node': 4,
        'trainer.total_training_steps': settings['steps'], 'trainer.total_epochs': 100,
        'trainer.critic_warmup': 0, 'trainer.val_before_train': False,
        'trainer.test_freq': settings['eval_freq'], 'trainer.save_freq': settings['save_freq'],
        # Prune only after the full bundle, including loader and rollout RNG, commits.
        'trainer.max_actor_ckpt_to_keep': None,
        'trainer.default_local_dir': str(Path(run)/'checkpoints'),
        'trainer.default_hdfs_dir': None, 'trainer.resume_mode': 'auto',
        'trainer.logger': ['console'] + (['wandb'] if settings['wandb_mode'] != 'disabled' else []),
        'trainer.project_name': settings['wandb_project'], 'trainer.experiment_name': Path(run).name,
        'ray_kwargs.ray_init.num_gpus': 4,
        'ray_kwargs.ray_init.address': 'local',
        'ssr.logical_world_size': 16, 'ssr.sequence_parallel_size': 2,
        'ssr.weights_freq': settings['weights_freq'], 'ssr.run': str(run),
    }
    for key, value in options.items():
        OmegaConf.update(cfg, key, value, merge=False, force_add=True)
    return cfg


def arrange_logical_batches(batch, logical_world=16, sp=2, physical_world=4, budget=32768):
    """Assign intact logical microbatches to physical SP groups with equal row counts.

    The global logical population is partitioned before physical dispatch. Each physical
    SP group executes an equal number of logical groups. All groups have equal numbers
    of backward calls, so FSDP collectives remain in lockstep.
    """
    import numpy as np
    import torch
    from .batching import virtual_rank_groups
    from verl.utils.seqlen_balancing import prepare_dynamic_batch
    if physical_world % sp or logical_world % physical_world:
        raise ValueError('Logical world size must divide evenly across physical SP groups')
    ranks = virtual_rank_groups(batch, logical_world, sp)
    count = max(min(len(ids), (int(batch.batch['attention_mask'][ids].sum()) + budget-1)//budget)
                for ids in ranks)
    labels = np.empty(len(batch), dtype=np.int64)
    owners = [[] for _ in range(physical_world//sp)]
    micro_id = 0
    for rank, ids in enumerate(ranks):
        _, pieces = prepare_dynamic_batch(batch.select_idxs(ids), max_token_len=budget,
                                         same_micro_num_in_dp=False, min_num_micro_batch=count)
        if len(pieces) != count:
            raise RuntimeError('Logical groups require an equal number of microbatches')
        owners[rank % len(owners)].extend(ids)
        for piece in pieces:
            labels[[ids[i] for i in piece]] = micro_id
            micro_id += 1
    batch.non_tensor_batch['ssr_microbatch'] = labels
    batch.reorder(torch.tensor([i for owner in owners for i in owner]))
    batch.meta_info['ssr_logical_microbatches'] = micro_id
    batch.meta_info['ssr_microbatches_per_group'] = count
    batch.meta_info['ssr_logical_group_rows'] = len(batch) // (logical_world // sp)
    batch.meta_info['ssr_logical_waves'] = logical_world // physical_world


def logical_microbatches(batch):
    """Keep each microbatch intact after physical DP/SP dispatch."""
    import numpy as np
    labels = batch.non_tensor_batch['ssr_microbatch']
    count = batch.meta_info['ssr_microbatches_per_group']
    # Execute slot 0 of every local logical group before moving to slot 1.
    order = sorted(set(labels), key=lambda label: (label % count, label // count))
    return [batch.select_idxs(np.flatnonzero(labels == label)) for label in order]


def capture_rng():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])


def worker_rngs(trainer, states=None):
    import ray
    workers = trainer.async_rollout_manager.agent_loop_workers
    if states is None:
        return ray.get([worker.ssr_rng_state.remote() for worker in workers])
    if len(states) != len(workers):
        raise ValueError('Checkpoint rollout worker count differs')
    ray.get([worker.ssr_rng_state.remote(state) for worker, state in zip(workers, states)])


def save_training_state(trainer, folder):
    import torch
    folder = Path(folder)
    torch.save({'workers': worker_rngs(trainer), 'controller': capture_rng()}, folder/'rollout_rng.pt')
    step = trainer.global_steps
    if step % trainer.config.ssr.weights_freq == 0:
        target = Path(trainer.config.ssr.run)/'weights'/f'step-{step}'
        source = folder/'actor/huggingface'
        if not any(source.glob('*.safetensors')):
            raise RuntimeError('Checkpoint has no exported model weights')
        temporary = target.with_name(target.name+'.partial')
        if temporary.exists():
            shutil.rmtree(temporary)
        shutil.copytree(source, temporary, copy_function=os.link)
        if target.exists():
            shutil.rmtree(target)
        temporary.rename(target)
    (folder/'complete.json').write_text(json.dumps({'step': step}))


def commit_checkpoint(trainer, folder):
    folder = Path(folder)
    if not (folder/'complete.json').is_file():
        raise ValueError('Cannot publish an incomplete checkpoint')
    latest = folder.parent/'latest_checkpointed_iteration.txt'
    temp = latest.with_suffix('.tmp')
    temp.write_text(str(trainer.global_steps))
    temp.replace(latest)
    for old in folder.parent.glob('global_step_*'):
        if old != folder and (old/'complete.json').is_file():
            shutil.rmtree(old)


class StepProfiles:
    """Consume new telemetry records once per optimizer step."""
    def __init__(self, run):
        self.run = Path(run)
        self.offsets = {}
        for name in ('gpu-samples.jsonl', 'search-events.jsonl',
                     'summary-kv-samples.jsonl', 'judge-kv-samples.jsonl'):
            path = self.run/name
            self.offsets[name] = path.stat().st_size if path.exists() else 0

    def rows(self, name):
        path = self.run/name
        if not path.exists():
            return
        with path.open() as stream:
            stream.seek(self.offsets[name])
            while True:
                line = stream.readline()
                # A writer may still be completing the last line. Retry it next time.
                if not line.endswith('\n'):
                    break
                self.offsets[name] = stream.tell()
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def collect(self):
        values = {}
        def add(key, value):
            if value is not None:
                values.setdefault(key, []).append(float(value))
        for row in self.rows('gpu-samples.jsonl'):
            totals = {}
            for process in row.get('processes', []):
                if process['role'] != 'other':
                    device = process['uuid']
                    totals[device] = totals.get(device, 0)+process['mib']/1024
            for device, gib in totals.items():
                add('gpu/'+device+'/vram_gib', gib)
            for device in row.get('devices', []):
                add('gpu/'+device['uuid']+'/utilization_pct', device['utilization_gpu'])
        for role in ('summary', 'judge'):
            for row in self.rows(role+'-kv-samples.jsonl'):
                for scheduler in row.get('schedulers', []):
                    for key, value in scheduler.items():
                        add(role+'/kv/'+key, value)
        output = {}
        for key, samples in values.items():
            output[key+'_max'] = max(samples)
            output[key+'_mean'] = sum(samples)/len(samples)
        responses = [row for row in self.rows('search-events.jsonl')
                     if row.get('event') == 'summary_response']
        output['summary/requests'] = len(responses)
        for key in ('prompt_tokens', 'output_tokens'):
            output['summary/'+key] = sum(row[key] for row in responses)
        output['summary/length_finishes'] = sum(row.get('finish_reason') == 'length' for row in responses)
        return output


def load_training_state(trainer, folder):
    import torch
    folder = Path(folder)
    if not (folder/'complete.json').is_file():
        raise ValueError('Checkpoint did not finish committing')
    state = torch.load(folder/'rollout_rng.pt', map_location='cpu', weights_only=False)
    worker_rngs(trainer, state['workers'])
    restore_rng(state['controller'])


def main():
    import argparse
    from omegaconf import OmegaConf
    from verl.trainer.main_ppo import run_ppo
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run_ppo(OmegaConf.load(args.config))


if __name__ == '__main__':
    main()
