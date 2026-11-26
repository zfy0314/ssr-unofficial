import asyncio
import copy
import json
from pathlib import Path
import random
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_resolved_training_contract(self):
        from ssr_mars.h100 import load_settings, service_command
        from ssr_mars.distributed import build_config
        from verl.utils.config import omega_conf_to_dataclass
        s = load_settings(ROOT/'config/h100-8gpu.json')
        c = build_config(s, Path('/tmp/ssr-config-test'))
        a, r = c.actor_rollout_ref.actor, c.actor_rollout_ref.rollout
        self.assertEqual((c.trainer.n_gpus_per_node, r.tensor_model_parallel_size, a.ulysses_sequence_parallel_size), (4, 2, 2))
        self.assertTrue(a.use_remove_padding)
        self.assertEqual(a.strategy, 'fsdp')
        self.assertFalse(a.fsdp_config.param_offload)
        self.assertFalse(a.fsdp_config.optimizer_offload)
        self.assertEqual(a.optim.lr, 1e-5)
        self.assertEqual((c.data.train_batch_size, r.n, c.trainer.total_training_steps), (64, 8, 60))
        self.assertIsNone(c.data.seed)
        self.assertIsNone(r.seed)
        self.assertEqual(a.logical_world_size, 16)
        self.assertNotEqual(c.data.train_files, c.data.val_files)
        self.assertEqual(c.data.val_max_samples, -1)
        self.assertIsNone(c.data.val_batch_size)
        self.assertFalse(c.data.validation_shuffle)
        self.assertEqual(r.val_kwargs.seed, 3407)
        self.assertEqual(r.val_kwargs.n, 1)
        self.assertEqual(r.engine_kwargs.sglang.attention_backend, 'fa3')
        from transformers import Qwen3VLConfig
        from omegaconf import OmegaConf
        model_config = Qwen3VLConfig()
        model_config._attn_implementation = OmegaConf.to_container(c.actor_rollout_ref.model.override_config.attn_implementation)
        self.assertEqual(model_config.text_config._attn_implementation, 'flash_attention_2')
        self.assertEqual(model_config.vision_config._attn_implementation, 'flash_attention_2')
        self.assertTrue(c.data.pseudo_inject_header)
        self.assertTrue(c.data.pseudo_header_actions)
        self.assertEqual(c.data.agent_name, 'ssr_tool_agent')
        self.assertFalse(r.parallel_reasoning_decoding.inject_pseudo_header)
        self.assertEqual(r.multi_turn.tool_response_truncate_side, 'middle')
        self.assertEqual(c.reward_model.reward_kwargs.faithful_score, .1)
        self.assertEqual(c.reward_model.reward_kwargs.candidates_path, r.parallel_reasoning_decoding.candidates_path)
        # Structured dataclasses must accept the composed values before GPU setup.
        omega_conf_to_dataclass(a)
        omega_conf_to_dataclass(r)
        for role in ('summary', 'judge'):
            command = service_command(s, role)
            self.assertEqual(command[command.index('--tp-size')+1], '2')
            self.assertIn('--attention-backend', command)
            self.assertIn('--disable-custom-all-reduce', command)
            for disabled in ('--max-total-tokens', '--disable-cuda-graph', '--cuda-graph-bs',
                             '--disable-radix-cache', '--disable-chunked-prefill', '--nccl-port'):
                self.assertNotIn(disabled, command)
            self.assertEqual(command[command.index('--max-running-requests')+1],
                             '12' if role == 'summary' else '16')
        self.assertEqual(s['summary_concurrency'], 12)
        self.assertEqual(s['summary_timeout'], 300)

    def test_invalid_placement(self):
        from ssr_mars.h100 import load_settings
        config = json.loads((ROOT/'config/h100-8gpu.json').read_text())
        config['judge_gpus'] = [3, 7]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.json'; path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'distinct'):
                load_settings(path)

    def test_auxiliary_runtime_environment(self):
        from ssr_mars.h100 import load_settings, worker_environment
        s = load_settings(ROOT/'config/h100-8gpu.json')
        for role in ('summary', 'judge'):
            env = worker_environment(s, Path('/tmp/ssr-env-test'), role, s[role+'_gpus'])
            self.assertEqual(env['NCCL_NET_PLUGIN'], 'none')
            self.assertEqual(env['NCCL_TUNER_PLUGIN'], 'none')
            self.assertNotIn('WANDB_API_KEY', env)
            if role == 'judge':
                self.assertEqual(env['SGLANG_VLM_CACHE_SIZE_MB'], '8192')
            else:
                self.assertNotIn('SGLANG_VLM_CACHE_SIZE_MB', env)

    def test_judge_clients_use_valid_service_urls(self):
        from ssr_mars.h100 import load_settings
        from ssr_mars.distributed import build_config
        from verl.utils.reward_score.tool import judge_base_url
        from verl.workers.reward_manager.tool import ToolRewardManager
        from verl.experimental.reward.reward_loop.tool import ToolRewardLoopManager
        s = load_settings(ROOT/'config/h100-8gpu.json')
        c = build_config(s, Path('/tmp/ssr-config-test'))
        expected = 'http://127.0.0.1:31001/v1'
        for url in ('127.0.0.1:31001', 'http://127.0.0.1:31001/', expected):
            self.assertEqual(judge_base_url(url), expected)
        with patch.dict('os.environ', SSR_JUDGE_MAX_RETRIES='17'), patch('openai.OpenAI') as client:
            ToolRewardManager(tokenizer=None, num_examine=0, **dict(c.reward_model.reward_kwargs))
            async def construct():
                return ToolRewardLoopManager(config=c, tokenizer=None)
            asyncio.run(construct())
            self.assertGreaterEqual(client.call_count, 3)  # driver plus train/validation workers
            for call in client.call_args_list:
                self.assertEqual(call.kwargs['base_url'], expected)
                self.assertEqual(call.kwargs['max_retries'], 17)


class RetrievalTests(unittest.TestCase):
    def test_shared_passages_independent_summaries(self):
        from ssr_mars.search_service import search_handler
        count = {'retrieval': 0, 'summary': 0}
        lock = threading.Lock()
        def retrieve(query):
            with lock: count['retrieval'] += 1
            time.sleep(.02)
            return [dict(doc_id=1, title='Title', content='Passage', score=1., wiki_id='1')]
        async def summarize(query, content):
            with lock:
                count['summary'] += 1
                n = count['summary']
            return 'sample-'+str(n)
        cfg = dict(wiki='index', e5_model='e5', topk=3, retriever_dtype='float16', retriever_max_length=256)
        handler = search_handler(cfg, '.', summarize, retrieve)
        request = dict(op='search', query='identical query', scope='one-question')
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: handler(request), range(8)))
        self.assertEqual(count['retrieval'], 1)
        self.assertEqual(count['summary'], 16)  # one passage + merge, per trajectory
        self.assertEqual(len(set(results)), 8)
        handler(dict(request, scope='another-question'))
        self.assertEqual(count['retrieval'], 2)

    def test_failed_retrieval_does_not_poison_retries(self):
        from ssr_mars.search_service import RetrievalCache
        cache = RetrievalCache()
        with self.assertRaises(RuntimeError):
            cache.retrieve('query', lambda: (_ for _ in ()).throw(RuntimeError('network')))
        first = cache.retrieve('query', lambda: [{'content': 'good'}])
        first[0]['content'] = 'mutation'
        self.assertEqual(cache.retrieve('query', lambda: None), [{'content': 'good'}])


class LogicalBatchTests(unittest.TestCase):
    def test_four_rank_loss_and_gradients(self):
        import numpy as np
        import torch
        from verl import DataProto
        from ssr_mars.batching import virtual_rank_groups
        from verl.utils.seqlen_balancing import prepare_dynamic_batch
        from ssr_mars.distributed import arrange_logical_batches, logical_microbatches
        n, width = 512, 100
        lengths = torch.tensor([2+(i*37)%97 for i in range(n)])
        mask = torch.arange(width)[None, :] < lengths[:, None]
        data = DataProto.from_dict(tensors={'attention_mask': mask, 'response_mask': mask,
            'row': torch.arange(n), 'input_ids': torch.zeros(n, width, dtype=torch.long)})
        ranks = virtual_rank_groups(data, 16, 2)
        count = max((int(lengths[ids].sum()) + 799) // 800 for ids in ranks)
        groups = []
        for ids in ranks:
            _, pieces = prepare_dynamic_batch(data.select_idxs(ids), 800,
                same_micro_num_in_dp=False, min_num_micro_batch=count)
            groups.extend([[ids[i] for i in piece] for piece in pieces])
        x = torch.randn(n, width, dtype=torch.float64, requires_grad=True)
        expected = sum(x[g][mask[g]].square().mean()*len(g)/n for g in groups)
        arrange_logical_batches(data, physical_world=4, budget=800)
        seen, counts, actual = [], [], 0
        for shard in data.chunk(2):  # two SP groups; each is replicated onto its two ranks
            pieces = logical_microbatches(shard)
            counts.append(len(pieces))
            slots = [int(p.non_tensor_batch['ssr_microbatch'][0]) %
                     data.meta_info['ssr_microbatches_per_group'] for p in pieces]
            self.assertEqual(slots, sorted(slots))
            self.assertEqual(data.meta_info['ssr_logical_waves'], 4)
            self.assertEqual(data.meta_info['ssr_logical_group_rows'], 64)
            for piece in pieces:
                ids = piece.batch['row']
                seen.extend(ids.tolist())
                actual = actual+x[ids][mask[ids]].square().mean()*len(ids)/64/8
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(sorted(seen), list(range(n)))
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        ga = torch.autograd.grad(actual, x, retain_graph=True)[0]
        ge = torch.autograd.grad(expected, x)[0]
        torch.testing.assert_close(ga, ge, rtol=1e-12, atol=1e-12)

    def test_rng_roundtrip(self):
        import numpy as np
        import torch
        from ssr_mars.distributed import capture_rng, restore_rng
        before = capture_rng()
        expected = (random.random(), np.random.rand(), torch.rand(4))
        restore_rng(before)
        actual = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(expected[0:2], actual[0:2])
        torch.testing.assert_close(expected[2], actual[2], rtol=0, atol=0)

    def test_validation_manifest(self):
        manifest = json.loads((ROOT/'config/validation-manifest.json').read_text())
        self.assertEqual([(k, v['length']) for k, v in manifest.items()],
                         [('mmsearch_end2end_only_image', 171), ('hr_mmsearch', 305), ('vstar_bench', 191)])
        self.assertEqual(sum(v['length'] for v in manifest.values()), 667)
        for name, info in manifest.items():
            self.assertEqual(info['repeat_time'], 1)
            self.assertFalse(Path(info['root']).is_absolute())
            reward = 'em_score_mcq' if name == 'vstar_bench' else 'llm_score'
            self.assertEqual(info['reward_fn'], [reward, 'format_score'])

    def test_default_sampler_and_loader_resume(self):
        import torch
        from omegaconf import OmegaConf
        from torchdata.stateful_dataloader import StatefulDataLoader
        from verl.trainer.main_ppo import create_rl_sampler
        config = OmegaConf.create(dict(seed=None, shuffle=True, sampler=None))
        rows = list(range(130))
        expected = list(torch.utils.data.RandomSampler(rows, generator=torch.Generator()))
        sampler = create_rl_sampler(config, rows)
        self.assertEqual(list(sampler), expected)
        loader = StatefulDataLoader(rows, sampler=create_rl_sampler(config, rows), batch_size=64, drop_last=True)
        iterator = iter(loader)
        next(iterator)
        state = loader.state_dict()
        next_batch = next(iterator)
        restored = StatefulDataLoader(rows, sampler=create_rl_sampler(config, rows), batch_size=64, drop_last=True)
        restored.load_state_dict(state)
        torch.testing.assert_close(next(iter(restored)), next_batch, rtol=0, atol=0)


class CheckpointTests(unittest.TestCase):
    def test_commit_retention_and_weights_survive(self):
        from ssr_mars.distributed import save_training_state, commit_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = SimpleNamespace(global_steps=20,
                config=SimpleNamespace(ssr=SimpleNamespace(run=tmp, weights_freq=20)))
            old = root/'checkpoints/global_step_15'
            old.mkdir(parents=True); (old/'complete.json').write_text('{}')
            (old.parent/'latest_checkpointed_iteration.txt').write_text('15')
            folder = old.with_name('global_step_20')
            hf = folder/'actor/huggingface'; hf.mkdir(parents=True)
            (hf/'model.safetensors').write_bytes(b'weights')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                commit_checkpoint(trainer, folder)
            self.assertTrue(old.exists())
            self.assertEqual((old.parent/'latest_checkpointed_iteration.txt').read_text(), '15')
            with patch('ssr_mars.distributed.worker_rngs', return_value=[{}]):
                save_training_state(trainer, folder)
            commit_checkpoint(trainer, folder)
            self.assertFalse(old.exists())
            self.assertEqual((folder.parent/'latest_checkpointed_iteration.txt').read_text(), '20')
            trainer.global_steps = 25
            next_folder = folder.with_name('global_step_25'); next_folder.mkdir()
            (next_folder/'complete.json').write_text('{"step":25}')
            commit_checkpoint(trainer, next_folder)
            self.assertFalse(folder.exists())
            self.assertEqual((root/'weights/step-20/model.safetensors').read_bytes(), b'weights')

    def test_resume_rejects_missing_optimizer_rank(self):
        from ssr_mars.h100 import validate_resume
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'checkpoints'
            folder = root/'global_step_5'; (folder/'actor').mkdir(parents=True)
            (root/'latest_checkpointed_iteration.txt').write_text('5')
            (folder/'complete.json').write_text('{"step":5}')
            for name in ('data.pt', 'rollout_rng.pt'):
                (folder/name).write_bytes(b'state')
            for kind in ('model', 'optim', 'extra_state'):
                for rank in range(4):
                    (folder/'actor'/f'{kind}_world_size_4_rank_{rank}.pt').write_bytes(b'shard')
            self.assertEqual(validate_resume(tmp), 5)
            (folder/'actor/optim_world_size_4_rank_3.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'optim_world_size_4_rank_3'):
                validate_resume(tmp)


class TelemetryTests(unittest.TestCase):
    def test_scheduler_metrics(self):
        from ssr_mars.token_budget import parse_scheduler_metrics
        payload = '\n'.join(f'sglang:{key}{{model_name="summary",tp_rank="0"}} {value}'
            for key, value in dict(num_used_tokens=4096, token_usage=.25, num_running_reqs=4,
                                   num_queue_reqs=7, max_total_num_tokens=16384).items())
        row, = parse_scheduler_metrics(payload)
        self.assertEqual((row.num_used_tokens, row.num_waiting_reqs, row.token_usage), (4096, 7, .25))
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            parse_scheduler_metrics('sglang:num_used_tokens 1\n')

    def test_profiles_do_not_double_count_or_consume_partial_lines(self):
        from ssr_mars.distributed import StepProfiles
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            events = root/'search-events.jsonl'
            event = dict(event='summary_response', prompt_tokens=100, output_tokens=20, finish_reason='length')
            events.write_text(json.dumps(event)+'\n')
            profiles = StepProfiles(root)
            with events.open('a') as stream:
                stream.write(json.dumps(event)+'\n'+json.dumps(event)[:10])
            metrics = profiles.collect()
            self.assertEqual(metrics['summary/requests'], 1)
            self.assertEqual(metrics['summary/prompt_tokens'], 100)
            self.assertEqual(profiles.collect()['summary/requests'], 0)
            with events.open('a') as stream:
                stream.write(json.dumps(event)[10:]+'\n')
            self.assertEqual(profiles.collect()['summary/length_finishes'], 1)


if __name__ == '__main__':
    unittest.main()
