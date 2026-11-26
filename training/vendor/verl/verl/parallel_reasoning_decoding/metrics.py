# Copyright 2025 SenseNova-MARS contributors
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
"""Rollout-side parallel reasoning decoding (candidate) metrics for wandb.

The loss-side candidate metrics (``actor/candidate_ppo_kl_mean``, ``candidate_ratio_max``,
``candidate_log_pi_new/old_chosen_mean``, ``candidate_n_spans``,
``candidate_backend_skew_chosen_mean_lp``) are emitted by
:func:`verl.parallel_reasoning_decoding.candidate_ppo_override.apply_candidate_override` and flow
to wandb through the actor's ``reduce_metrics`` path. This module adds the
*rollout-side* selection metrics (which candidate got picked, how often, how
concentrated) from the per-trajectory ``candidate_picks`` / ``reasoning_candidate_spans``
recorded by the SSR agent loop. Returns ``{}`` when parallel reasoning decoding
is off (so it is a no-op for baseline runs).

Metric names use ``_mean`` / ``_total`` suffixes so the fully-async metrics
aggregator (``detach_utils._get_aggregation_type``) reduces them correctly
(avg / sum) across micro-steps.
"""

from __future__ import annotations

import math
from typing import Any


def _per_sample(non_tensor: dict, key: str):
    arr = non_tensor.get(key) if non_tensor else None
    return arr


def compute_candidate_rollout_metrics(batch: Any) -> dict[str, float]:
    """Aggregate per-trajectory candidate picks into ``candidate/*`` wandb scalars.

    Reads ``batch.non_tensor_batch["candidate_picks"]`` (list per trajectory of
    ``{turn, entry_id, chosen_idx, sampled_logp}``) and/or ``["reasoning_candidate_spans"]``
    (list per trajectory of span dicts). Emits:

      * ``candidate/candidate_spans_per_traj_mean`` -- avg candidate decisions per trajectory.
      * ``candidate/frac_traj_with_candidate_mean`` -- fraction of trajectories with >=1 candidate pick.
      * ``candidate/sampled_logp_mean``          -- avg rollout log pi_T_old(chosen).
      * ``candidate/select_entropy_mean``        -- entropy (nats) of the selection
        distribution over candidates (low => collapse to one candidate; high => uniform).
      * ``candidate/select_frac/<entry_id>_mean`` -- per-candidate selection fraction.
      * ``candidate/n_candidate_spans_total``        -- total candidate picks this step.

    Returns ``{}`` if no candidate metadata is present (parallel reasoning decoding off).
    """
    non_tensor = getattr(batch, "non_tensor_batch", None)
    picks_arr = _per_sample(non_tensor, "candidate_picks")
    spans_arr = _per_sample(non_tensor, "reasoning_candidate_spans")
    if picks_arr is None and spans_arr is None:
        return {}

    n_traj = len(picks_arr) if picks_arr is not None else len(spans_arr)
    if n_traj == 0:
        return {}

    total_spans = 0
    traj_with_candidate = 0
    logps: list[float] = []
    sel_counts: dict[str, int] = {}

    for i in range(n_traj):
        picks = picks_arr[i] if picks_arr is not None else None
        spans = spans_arr[i] if spans_arr is not None else None
        items = picks if picks else spans
        if items:
            traj_with_candidate += 1
            total_spans += len(items)
        for p in (picks or []):
            eid = p.get("entry_id", "unknown")
            sel_counts[eid] = sel_counts.get(eid, 0) + 1
            lp = p.get("sampled_logp")
            if lp is not None:
                logps.append(float(lp))

    m: dict[str, float] = {
        "candidate/candidate_spans_per_traj_mean": total_spans / n_traj,
        "candidate/frac_traj_with_candidate_mean": traj_with_candidate / n_traj,
    }
    if logps:
        m["candidate/sampled_logp_mean"] = sum(logps) / len(logps)

    total_picks = sum(sel_counts.values())
    if total_picks:
        m["candidate/n_candidate_spans_total"] = float(total_picks)
        entropy = 0.0
        for eid, c in sorted(sel_counts.items()):
            frac = c / total_picks
            m[f"candidate/select_frac/{eid}_mean"] = frac
            if frac > 0.0:
                entropy -= frac * math.log(frac)
        m["candidate/select_entropy_mean"] = entropy
    return m


