"""Contracts for sampled SSR rollouts and their training rewards."""
import asyncio
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from verl.parallel_reasoning_decoding.candidate_score import score_candidates, select_candidate
from verl.utils.reward_score.format_check import _validate_format_from_response
from verl.utils.reward_score.tool import compute_format_score, extract_final_answer, extract_solution_for_mcq


class ScoringTests(unittest.IsolatedAsyncioTestCase):
    async def test_multimodal_prefix_probe_and_serial_candidate_alignment(self):
        prefix = [1, 2, 3, 4, 5]
        calls = []
        active = 0

        async def post(url, payload):
            nonlocal active
            active += 1
            self.assertEqual(active, 1)
            await asyncio.sleep(0)
            calls.append(payload)
            if payload['input_ids'] == prefix:
                records = [(None, 1), (-.1, 2), (-.2, 3)]
            else:
                self.assertEqual(payload['logprob_start_len'], 2)
                records = [(None, 3)] + [(-token/10, token) for token in payload['input_ids'][5:]]
            active -= 1
            return {'meta_info': {'input_token_logprobs': records}}

        scores = await score_candidates(post, '', prefix, ['image'], {'r_b': [9], 'r_a': [7, 8]})
        self.assertEqual(len(calls), 3)
        self.assertEqual([c['image_data'] for c in calls], [['image']]*3)
        self.assertEqual(list(scores), ['r_a', 'r_b'])
        self.assertAlmostEqual(scores['r_a']['mean_lp'], -.75)
        self.assertEqual(scores['r_a']['per_token_lp'], [-.7, -.8])
        self.assertAlmostEqual(scores['r_b']['mean_lp'], -.9)

    async def test_candidate_mask_and_sampled_action_parameters(self):
        from verl.experimental.agent_loop.ssr_tool_agent_loop import SSRToolAgentLoop
        from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop

        agent = object.__new__(SSRToolAgentLoop)
        agent._cd_enable = True
        agent._cd_candidates = [dict(entry_id='r_a', token_ids=[7, 8], n_tokens=2)]
        agent._cd_max_cand_len = 2
        agent._cd_temperature = 1.
        agent.response_length = 100
        agent._candidate_spans = []
        agent._candidate_picks = []
        requests = []

        async def score(request_id, input_ids, image_data, logprob_start_len):
            requests.append((request_id, list(input_ids), logprob_start_len))
            if logprob_start_len == 0:
                return [(None, 1), (-.1, 2), (-.2, 3)]
            return [(None, 3), (-.7, 7), (-.8, 8)]

        agent.server_manager = SimpleNamespace(score_input_logprobs=score)
        data = SimpleNamespace(prompt_ids=[1, 2, 3], response_mask=[], response_logprobs=[],
                               image_data=['image'], request_id='trajectory', metrics={}, assistant_turns=0)
        params = dict(temperature=1., top_p=1., top_k=-1, presence_penalty=1.5, logprobs=True)

        async def action(self, state, sampling, ignore_termination):
            self.assertion = dict(sampling)
            state.prompt_ids.append(20)
            state.response_mask.append(1)
            state.response_logprobs.append(-.25)
            return 'action'

        with patch.object(ToolAgentLoop, '_handle_generating_state', action):
            for turn in range(2):
                data.assistant_turns = turn
                self.assertEqual(await agent._handle_generating_state(data, params), 'action')
                self.assertEqual(agent.assertion, params)

        self.assertEqual([r[2] for r in requests], [0, 2, 0, 2])
        self.assertEqual(data.response_mask, [1, 0, 1, 1, 0, 1])
        self.assertEqual(data.response_logprobs, [0., 0., -.25, 0., 0., -.25])
        self.assertEqual([s['rel_start'] for s in agent._candidate_spans], [0, 3])
        self.assertEqual([s['all_mean_lp_old'] for s in agent._candidate_spans], [[-.75], [-.75]])


class RewardAndSamplingTests(unittest.TestCase):
    def test_positive_temperature_samples_both_candidates_reproducibly(self):
        def draws():
            generator = torch.Generator().manual_seed(42)
            return [select_candidate([-.5, -.5], 1., generator=generator) for _ in range(24)]
        first = draws()
        self.assertEqual(first, draws())
        self.assertEqual({index for index, _ in first}, {0, 1})
        for _, logp in first:
            self.assertAlmostEqual(logp, -math.log(2))

    def test_standard_format_and_answer_extraction(self):
        valid = '<thinking>Search.</thinking><tool_call>{"name":"text_search_tool","arguments":{"query":"x"}}</tool_call><|im_end|><|im_start|>assistant<thinking>Answer.</thinking><answer>A</answer>'
        self.assertTrue(_validate_format_from_response(valid))
        self.assertEqual(extract_final_answer(valid), 'A')
        self.assertEqual(extract_solution_for_mcq(valid), 'A')
        self.assertFalse(_validate_format_from_response(valid.replace('<answer>A</answer>', '<answer> </answer>')))
        self.assertFalse(_validate_format_from_response(valid.replace('{"name":"text_search_tool","arguments":{"query":"x"}}', '{bad}')))
        self.assertFalse(_validate_format_from_response('<tool_call>{"name":"answer","arguments":{"final_answer":"A"}}</tool_call>'))

    def test_format_bonus_preserves_faithfulness_and_tool_error_gates(self):
        for faithful, expected in [(True, .5), (False, .4)]:
            with patch('verl.utils.reward_score.faithful_actions.faithful_diagnostics',
                       return_value={'all_faithful': faithful}):
                self.assertAlmostEqual(compute_format_score('response', None, format_score=.4,
                    faithful_score=.1, is_valid_format=True, data_non_tensor_batch={}), expected)
                self.assertEqual(compute_format_score('response', None, format_score=.4,
                    faithful_score=.1, is_valid_format=False, data_non_tensor_batch={}), 0.)
                self.assertEqual(compute_format_score('response', None, format_score=.4,
                    faithful_score=.1, is_valid_format=True,
                    data_non_tensor_batch={'tool_rewards': [-1]}), 0.)


class WorkerContractsTests(unittest.IsolatedAsyncioTestCase):
    async def test_grouped_questions_keep_independent_sampled_trajectories(self):
        import numpy as np
        from omegaconf import OmegaConf
        from unittest.mock import AsyncMock
        from verl import DataProto
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorkerBase

        worker = object.__new__(AgentLoopWorkerBase)
        worker.config = OmegaConf.create({'ssr': {'enabled': True}, 'actor_rollout_ref': {'rollout': {
            'do_sample': True, 'temperature': 1., 'top_p': 1., 'top_k': -1,
            'repetition_penalty': 1., 'presence_penalty': 1.5, 'calculate_log_probs': True,
            'seed': 100, 'agent': {'default_agent_loop': 'ssr_tool_agent'},
        }}})
        rows = []
        async def rollout(params, trajectory, **kwargs):
            rows.append((dict(params), kwargs))
            return kwargs['index']
        worker._run_agent_loop = rollout
        worker._postprocess = lambda outputs: SimpleNamespace(meta_info={})
        worker.reward_manager_worker = SimpleNamespace(get_and_reset_judge_stats=
            SimpleNamespace(remote=AsyncMock(return_value={'judge_llm_total': 4})))
        shared = {'text_search_tool': {'create_kwargs': {}}}
        batch = DataProto.from_dict(non_tensors={
            'index': np.array([0, 0, 1, 1]),
            'uid': np.array(['a', 'a', 'b', 'b'], dtype=object),
            'tools_kwargs': np.array([shared]*4, dtype=object),
        }, meta_info={'global_steps': 7})
        trajectory = [{'rollout_n': i % 2} for i in range(4)]
        with patch('verl.experimental.agent_loop.agent_loop.get_trajectory_info',
                   AsyncMock(return_value=trajectory)):
            output = await worker.generate_sequences(batch)
        self.assertEqual(len(rows), 4)
        self.assertEqual([p['seed'] for p, _ in rows], [100, 101, 100, 101])
        self.assertEqual([p['temperature'] for p, _ in rows], [1.]*4)
        self.assertEqual([kw['agent_name'] for _, kw in rows], ['ssr_tool_agent']*4)
        self.assertEqual([kw['tools_kwargs']['text_search_tool']['create_kwargs']['dedup_scope']
                          for _, kw in rows], ['7:False:a', '7:False:a', '7:False:b', '7:False:b'])
        self.assertEqual(shared, {'text_search_tool': {'create_kwargs': {}}})
        self.assertEqual(output.meta_info['judge_llm_stats']['judge_llm_total'], 4)

    async def test_reward_worker_reports_infrastructure_failure_flag(self):
        import numpy as np
        from pathlib import Path
        from verl import DataProto
        from ssr_mars.h100 import load_settings
        from ssr_mars.distributed import build_config
        from verl.experimental.reward.reward_loop.tool import ToolRewardLoopManager

        root = Path(__file__).resolve().parents[1]
        settings = load_settings(root/'config/h100-8gpu.json')
        config = build_config(settings, Path('/tmp/ssr-reward-test'))
        tokenizer = SimpleNamespace(eos_token='<eos>', decode=lambda ids: '<thinking>Answer.</thinking><answer>A</answer>')
        with patch('openai.OpenAI'):
            worker = ToolRewardLoopManager(config, tokenizer)
        worker.faithful_score = 0.
        batch = DataProto.from_dict(tensors={
            'prompts': torch.tensor([[1]]), 'responses': torch.tensor([[2]]),
            'attention_mask': torch.tensor([[1, 1]]),
        }, non_tensors={
            'reward_model': np.array([{'ground_truth': 'A', 'reward_fn': ['format_score'],
                                       'unused_reward_fn': []}], dtype=object),
            'tool_stats': np.array([[{'error_type': 'infra_error'}]], dtype=object),
        })
        result = await worker.run_single(batch)
        self.assertAlmostEqual(result['reward_score'], .4)
        self.assertEqual(result['reward_extra_info']['reward_zero'], 0.)
        self.assertEqual(result['reward_extra_info']['infra_error'], 1.)
