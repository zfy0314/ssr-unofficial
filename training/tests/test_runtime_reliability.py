"""CPU regression tests for service lifecycle and shared training contracts."""
import ast
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def function_from_source(relative, name, namespace):
    """Exercise a function without importing unrelated CUDA-only dependencies."""
    tree = ast.parse((ROOT/relative).read_text())
    fn = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), relative, 'exec'), namespace)
    return namespace[name]


class RuntimeTests(unittest.TestCase):
    def test_transformers_attention_setter(self):
        from transformers import Qwen3VLConfig
        update = function_from_source('vendor/verl/verl/utils/model.py', 'update_model_config', {})
        config = Qwen3VLConfig()
        update(config, {'attn_implementation': {'': 'flash_attention_2',
            'text_config': 'flash_attention_2', 'vision_config': 'flash_attention_2'}})
        self.assertEqual(config.text_config._attn_implementation, 'flash_attention_2')
        self.assertEqual(config.vision_config._attn_implementation, 'flash_attention_2')

    def test_explicit_split_forwarded_with_neutral_filename(self):
        import sys
        import torch
        from omegaconf import OmegaConf
        class Dataset:
            def __init__(self, data_files, tokenizer, processor, config, max_samples, is_train):
                self.is_train = is_train
        ns = dict(import_external_libs=lambda x: None,
            load_extern_type=lambda *a, **kw: Dataset, RLHFDataset=Dataset)
        # All optional imports inside this factory are replaced by lightweight modules.
        with patch.dict(sys.modules, {
            'verl.utils.dataset.rl_dataset': SimpleNamespace(RLHFDataset=Dataset),
            'verl.utils.import_utils': SimpleNamespace(load_extern_type=lambda *a, **kw: Dataset),
        }):
            make = function_from_source('vendor/verl/verl/trainer/main_ppo.py', 'create_rl_dataset', ns)
            cfg = OmegaConf.create({'custom_cls': {'path': None}})
            for split in (True, False):
                self.assertEqual(make('neutral.json', cfg, None, None, is_train=split).is_train, split)

    def test_environment_removes_allocator_and_propagates_flags(self):
        from ssr_mars.h100 import load_settings, worker_environment
        cfg = load_settings(ROOT/'config/h100-8gpu.json')
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);(run/'wandb-id.txt').write_text('test')
            with patch.dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTORCH_ALLOC_CONF='expandable_segments:True'):
                env=worker_environment(cfg,run,'trainer',cfg['actor_gpus'])
            self.assertNotIn('PYTORCH_ALLOC_CONF',env)
            self.assertNotIn('PYTORCH_CUDA_ALLOC_CONF',env)
            self.assertEqual(env['SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK'],'1')
            self.assertEqual(env['SSR_JUDGE_MAX_RETRIES'],'30')
            self.assertIn(str(ROOT.parent/'src'),env['PYTHONPATH'])

    def test_recovery_bounded_and_no_duplicate_live_process(self):
        from ssr_mars.recovery import AuxiliaryRecovery
        recovery=AuxiliaryRecovery(2)
        alive=Mock();alive.poll.return_value=None
        dead=Mock(pid=123,returncode=1);dead.poll.return_value=1
        launch=Mock(return_value=alive)
        self.assertIs(recovery.recover('judge',alive,launch),alive)
        launch.assert_not_called()
        with patch('ssr_mars.recovery.os.killpg'):
            for _ in range(2):self.assertIs(recovery.recover('judge',dead,launch),alive)
            with self.assertRaises(RuntimeError):recovery.recover('judge',dead,launch)
            with self.assertRaises(RuntimeError):recovery.recover('retriever',dead,launch)
        self.assertEqual(launch.call_count,2)

    def test_patch_rejects_unknown_source(self):
        from ssr_mars.sglang_compat import patch_source
        with self.assertRaises(RuntimeError):patch_source('unexpected source')

    def test_shared_tokenization_preserves_order_and_tags(self):
        from ssr.common.library import tokenize_entries, descriptions
        entries={'z':{'text':' Z ','expected_actions':['answer']},'a':{'text':'A'}}
        tokenizer=SimpleNamespace(encode=lambda s,**kw:list(s.encode()), decode=lambda ids,**kw:bytes(ids).decode())
        self.assertEqual(list(tokenize_entries(entries,tokenizer)),['z','a'])
        result=tokenize_entries(entries,tokenizer,sort_keys=True,tag='strategy',check_roundtrip=True)
        self.assertEqual(list(result),['a','z'])
        self.assertEqual(bytes(result['z']).decode(),'<strategy>Z</strategy>')
        self.assertEqual(descriptions(entries,omit_empty_actions=True,strip_text=False),
            ['[0] "A"','[1] " Z "  (expected action: answer)'])

    def test_logprob_clamp_preserves_valid_tokens(self):
        import textwrap
        import torch
        from ssr_mars.sglang_compat import NEW
        namespace = dict(torch=torch, self=SimpleNamespace(model_config=SimpleNamespace(vocab_size=151936)),
                         extend_input_logprob_token_ids=[-1, 0, 20, 151935, 1000000000])
        exec(textwrap.dedent(NEW), namespace)
        self.assertEqual(namespace['extend_input_logprob_token_ids'].tolist(), [0, 0, 20, 151935, 151935])

    def test_training_image_geometry_matches_pinned_helper(self):
        import math
        from typing import Optional, Tuple
        from ssr.common.images import smart_resize
        spec = importlib.util.find_spec('qwen_vl_utils')
        path = Path(spec.origin).parent/'vision_process.py'
        tree = ast.parse(path.read_text())
        names = {'smart_resize', 'round_by_factor', 'ceil_by_factor', 'floor_by_factor'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        namespace = dict(math=math, Optional=Optional, Tuple=Tuple, MAX_RATIO=200)
        exec(compile(ast.Module(body=nodes,type_ignores=[]), str(path), 'exec'), namespace)
        for h,w in [(1,1),(31,57),(200,300),(1080,1920),(4096,4096),(29,28),(100,19000)]:
            for factor in (28,32):
                kw=dict(factor=factor,min_pixels=65536,max_pixels=8294400)
                self.assertEqual(smart_resize(h,w,truncate_before_rounding=False,**kw),
                                 namespace['smart_resize'](h,w,**kw))

    def test_atomic_concurrent_writes(self):
        from ssr.common.io import atomic_json
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'nested/state.json'
            with ThreadPoolExecutor(8) as pool:list(pool.map(lambda i:atomic_json(path,{'i':i}),range(30)))
            self.assertIn(json.loads(path.read_text())['i'],range(30))
            self.assertEqual(list(path.parent.glob('.*')),[])


class HTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_remains_live_and_shuts_down(self):
        from fastapi import FastAPI
        spec=importlib.util.spec_from_file_location('http_utils',ROOT/'vendor/verl/verl/workers/rollout/utils.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        app=FastAPI()
        @app.get('/health')
        async def health():return {'ok':True}
        port,task=await module.run_unvicorn(app,SimpleNamespace(),'127.0.0.1')
        try:
            for _ in range(2):
                reader,writer=await asyncio.open_connection('127.0.0.1',port)
                writer.write(b'GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n');await writer.drain()
                self.assertIn(b'200 OK',await reader.read())
                writer.close();await writer.wait_closed()
                await asyncio.sleep(.05)
            self.assertFalse(task.done())
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
