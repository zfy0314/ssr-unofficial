"""Candidate metadata and model-facing prompt contracts."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CandidateInterfacesTests(unittest.TestCase):
    def test_prompt_variants_keep_their_content(self):
        from verl.parallel_reasoning_decoding.pseudo_prompt import build_pseudo_system_prompt
        entries = json.loads((ROOT/'config/library.json').read_text())['entries']
        expected = {
            False: 'c98ce075de1336fddf0cb2e46cf6221c0d9539222ba5e3379f674f8ccb7fb147',
            True: 'e01c43d9bf28e8d8ed2f18c3058067e8bca6b52d78b1c4f7a1c558e9913f495e',
        }
        for actions, digest in expected.items():
            prompt = build_pseudo_system_prompt(entries, include_expected_actions=actions)
            self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), digest)

    def test_rollout_selection_metadata_reaches_metrics(self):
        from verl.parallel_reasoning_decoding.metrics import compute_candidate_rollout_metrics
        batch = SimpleNamespace(non_tensor_batch={
            'candidate_picks': [[dict(turn=0, entry_id='r_A', chosen_idx=0, sampled_logp=-.5)]],
            'reasoning_candidate_spans': [[dict(rel_start=0, K=2, chosen_idx=0)]],
        })
        metrics = compute_candidate_rollout_metrics(batch)
        self.assertEqual(metrics['candidate/candidate_spans_per_traj_mean'], 1.)
        self.assertEqual(metrics['candidate/select_frac/r_A_mean'], 1.)
        self.assertEqual(metrics['candidate/sampled_logp_mean'], -.5)
