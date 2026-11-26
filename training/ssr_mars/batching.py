"""Logical rank partitioning for distributed actor batches."""


def virtual_rank_groups(data, world_size, sp_size):
    """Balance FSDP shards, then emulate adjacent SP all-gathers on CPU."""
    from verl.utils.seqlen_balancing import calculate_workload,get_seqlen_balanced_partitions
    n=len(data)
    if world_size<1 or sp_size<1 or world_size%sp_size or n%world_size:
        raise ValueError('Batch must divide virtual world size; SP size must divide world size')
    if world_size==1:
        return [list(range(n))]
    work=calculate_workload(data.batch['attention_mask'].sum(-1).cpu())
    shards=get_seqlen_balanced_partitions(work,world_size,equal_size=True)
    ordered=[]
    for shard in shards:
        shard.sort(key=lambda i:(work[i],i))
        ordered.append(shard[::2]+shard[1::2][::-1])
    return [[i for shard in ordered[start:start+sp_size] for i in shard]
            for start in range(0,world_size,sp_size)]
