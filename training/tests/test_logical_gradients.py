"""Numerical and distributed checks for logical backward accumulation."""
from datetime import timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from ssr_mars.logical_gradients import LogicalGradientReducer, ShardReduction, install_logical_reducer


def _distributed_backward(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    try:
        precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                   buffer_dtype=torch.float32)
        layers = []
        for scale in (2, 1, 3):
            linear = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            with torch.no_grad():
                linear.weight.copy_(torch.eye(4)*scale)
            layers.append(FSDP(linear, device_id=torch.device('cpu'), use_orig_params=True,
                               mixed_precision=precision))
        model = FSDP(torch.nn.Sequential(*layers), device_id=torch.device('cpu'),
                     use_orig_params=True, mixed_precision=precision)
        reducer = install_logical_reducer(model, 16)
        # Each wave represents four logical ranks. Two slots should contribute
        # 0.5 then 1.0, with one BF16 accumulation for each slot.
        gradients = ((256, 1, -256, 1), (512, 2, -512, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=.125)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            for slot, values in enumerate(gradients):
                for wave, value in enumerate(values):
                    output = model(torch.ones(1, 4, dtype=torch.bfloat16))
                    reducer.begin(slot*4+wave)
                    (output.sum()*value).backward()
                    reducer.end()
            reducer.finish()
            with FSDP.summon_full_params(model, with_grads=True, rank0_only=False):
                if step == 0:
                    for layer, factor in zip(layers, (3, 6, 2)):
                        torch.testing.assert_close(layer.module.weight.grad,
                            torch.full((4, 4), 1.5*factor, dtype=torch.bfloat16), rtol=0, atol=0)
                for param in model.parameters():
                    if not torch.isfinite(param.grad).all():
                        raise AssertionError('Nonfinite logical gradient')
            optimizer.step()
            if any(state.pending is not None for state in reducer.states):
                raise AssertionError('Gradient buffers leaked across optimizer steps')
    finally:
        dist.destroy_process_group()


class LogicalGradientTests(unittest.TestCase):
    def test_rounds_once_after_all_waves(self):
        owner = LogicalGradientReducer(16, 4)
        state = ShardReduction(owner, None)
        owner.states.append(state)
        accumulated = torch.zeros(4, dtype=torch.bfloat16)

        def reduce_scatter(output, gradient, group):
            # Four identical physical-rank contributions for this fixture.
            output.copy_(gradient[:4]*4)

        with patch('torch.distributed.reduce_scatter_tensor', side_effect=reduce_scatter):
            for index, value in enumerate([256, 1, -256, 1, 512, 2, -512, 2]):
                owner.begin(index)
                output = torch.empty(4)
                state.reduce(torch.full((16,), float(value)), output)
                owner.end()
                accumulated.add_(output.to(torch.bfloat16))
        owner.finish()
        torch.testing.assert_close(accumulated, torch.full((4,), 1.5, dtype=torch.bfloat16), rtol=0, atol=0)
        sequential = torch.zeros(4, dtype=torch.bfloat16)
        for value in [256, 1, -256, 1, 512, 2, -512, 2]:
            sequential.add_(torch.full((4,), value/4, dtype=torch.bfloat16))
        self.assertFalse(torch.equal(accumulated, sequential))

    def test_incomplete_slot_cannot_step(self):
        owner = LogicalGradientReducer(16, 4)
        state = ShardReduction(owner, None)
        owner.states.append(state)
        owner.begin(0)
        with patch('torch.distributed.reduce_scatter_tensor', side_effect=lambda out, grad, group: out.zero_()):
            state.reduce(torch.ones(16), torch.empty(4))
        owner.end()
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            owner.finish()

    def test_four_process_fsdp_backward(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_distributed_backward, args=((Path(tmp)/'rendezvous').as_uri(),),
                     nprocs=4, join=True)


if __name__ == '__main__':
    unittest.main()
