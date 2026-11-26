"""Reduce logical backward slots in FP32 before accumulating BF16 gradients."""


class ShardReduction:
    """One FSDP unit's contribution across successive physical waves."""

    def __init__(self, owner, process_group):
        self.owner = owner
        self.process_group = process_group
        self.pending = None

    def reduce(self, gradient, output):
        import torch
        import torch.distributed as dist
        owner = self.owner
        if owner.backward is None or self in owner.called:
            raise RuntimeError('Unexpected or duplicate logical gradient reduction')
        if gradient.dtype != torch.float32 or output.dtype != torch.float32:
            raise RuntimeError('Logical reduction requires FP32 communication tensors')
        owner.called.add(self)
        wave = owner.backward % owner.waves
        if (self.pending is None) != (wave == 0):
            raise RuntimeError('Incomplete logical gradient slot')
        gradient.div_(owner.predivide)
        dist.reduce_scatter_tensor(output, gradient, group=self.process_group)
        if wave == 0:
            self.pending = output.clone()
        else:
            self.pending.add_(output)
        if wave + 1 == owner.waves:
            output.copy_(self.pending.div_(owner.postdivide))
            self.pending = None
        else:
            # FSDP casts this output to parameter dtype and accumulates it. Delay
            # the nonzero contribution until all logical ranks have participated.
            output.zero_()


def _reduce_shard(state, gradient, output):
    state.reduce(gradient, output)


class LogicalGradientReducer:
    def __init__(self, logical_world, physical_world):
        if logical_world < physical_world or logical_world % physical_world:
            raise ValueError('Logical world size must be a multiple of the physical world size')
        self.waves = logical_world // physical_world
        self.logical_world = logical_world
        # Power-of-two prescaling keeps large gradients within range before SUM.
        self.predivide = 1
        while logical_world % self.predivide == 0 and logical_world / self.predivide > self.predivide:
            self.predivide *= 2
        self.postdivide = logical_world / self.predivide
        self.backward = None
        self.next_backward = 0
        self.called = set()
        self.expected = None
        self.states = []

    def begin(self, index):
        if self.backward is not None or index != self.next_backward:
            raise RuntimeError('Logical backward calls must be consecutive')
        self.backward = index
        self.called = set()

    def end(self):
        if self.backward is None or not self.called:
            raise RuntimeError('Logical backward did not reduce any gradients')
        if self.backward % self.waves == 0:
            self.expected = self.called.copy()
        elif self.called != self.expected:
            raise RuntimeError('FSDP units differ between logical backward waves')
        self.next_backward += 1
        self.backward = None

    def finish(self):
        if self.backward is not None or self.next_backward % self.waves:
            raise RuntimeError('Optimizer step attempted during an incomplete logical slot')
        if any(state.pending is not None for state in self.states):
            raise RuntimeError('Uncommitted logical gradients remain')
        self.next_backward = 0
        self.called.clear()
        self.expected = None


def install_logical_reducer(module, logical_world):
    """Install before the first forward; retain separate buffers for each FSDP unit."""
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
    if not isinstance(module, FSDP):
        raise TypeError('Logical gradient reduction requires FSDP1')
    physical_world = dist.get_world_size(module.process_group)
    owner = LogicalGradientReducer(logical_world, physical_world)
    units = FSDP.fsdp_modules(module)
    for unit in units:
        if unit.sharding_strategy != ShardingStrategy.FULL_SHARD:
            raise ValueError('Logical gradient reduction requires FULL_SHARD')
        if unit.cpu_offload.offload_params or unit.mixed_precision.reduce_dtype != torch.float32:
            raise ValueError('Logical gradient reduction requires GPU-resident FP32 reduction')
        if dist.get_world_size(unit.process_group) != physical_world:
            raise ValueError('All FSDP units must use the same physical world size')
    module.register_comm_hook(None, _reduce_shard)
    # FSDP1 installs a shared state on nested units. Bind per-unit state using
    # the PyTorch 2.9 hook-state field so equal-shaped layers cannot share buffers.
    for unit in units:
        if unit._comm_hook is not _reduce_shard:
            raise RuntimeError('FSDP communication-hook registration failed')
        state = ShardReduction(owner, unit.process_group)
        unit._comm_hook_state = state
        owner.states.append(state)
    module._ssr_logical_reducer = owner
    return owner
