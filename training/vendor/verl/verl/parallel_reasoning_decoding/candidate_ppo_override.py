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
"""Candidate-PPO override for parallel reasoning decoding (verl FSDP actor).

Operates on response-aligned ``(bsz, response_length)`` log-prob tensors. It does
NOT introduce a new ``PolicyLossFn``; instead :func:`apply_candidate_override`
rewrites ``log_prob`` / ``old_log_prob`` at each candidate span's first token so the
downstream standard PPO clip carries the *candidate-level* PPO ratio there. The
``response_mask`` already encodes ``[1, 0, ..., 0]`` over each span (set on the
rollout side), so exactly one PPO term per candidate decision contributes.

Hierarchical policy:

    pi_T(i | x) = softmax_i( mean_lp(x) / T )

The update recomputes only the CHOSEN candidate's ``mean_lp`` from the in-batch
actor logits (differentiable) and holds the other N-1 at their rollout values
(detached).

Because the policy rolls out at temperature 1.0, verl's per-token ``log_prob`` (which
divides logits by that rollout temperature, a no-op at 1.0) IS the raw per-token
log-prob, so ``mean_lp_chosen_new = log_prob[span].mean()`` directly. The caller
asserts ``temperature == 1.0`` before invoking this; the T != 1 raw-logit path is
unsupported by this function.

Mitigations (config-gated by the caller):
  * backend_skew_refresh: re-anchor ``all_mean_lp_old[chosen]`` to the
    in-batch recompute, so the candidate ratio is ~1 when on-policy (cancels the
    SGLang<->FSDP backend skew that otherwise makes the ratio != 1 at step 0).
  * grad_scale_K: scale the candidate-position gradient by K to undo the
    1/K per-token spreading (forward value unchanged).
  * zero-KL at candidate positions: returned ``kl_mask`` has the candidate
    span_start positions zeroed; the caller uses it for the KL-loss reduction
    only (the per-token reference KL is dimensionally meaningless there).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

_T_FLOOR = 1e-3  # guard against a misconfigured temperature -> inf/0


def apply_candidate_override(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    spans_per_sample: Any,
    *,
    backend_skew_refresh: bool = True,
    grad_scale_K: bool = True,
    advantages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Rewrite log-probs at candidate span starts with the candidate-level log-policies.

    Args:
        log_prob: (bsz, response_length) current-policy per-token log-probs
            (differentiable). At ``T_rollout == 1`` these are raw log-probs.
        old_log_prob: (bsz, response_length) old-policy per-token log-probs (detached).
        response_mask: (bsz, response_length) 1 at loss positions. Candidate spans are
            already ``[1, 0, ..., 0]`` (set on the rollout side).
        spans_per_sample: per-sample iterable (len == bsz). Each element is a list
            of span dicts ``{rel_start, K, chosen_idx, all_mean_lp_old (list[N]),
            temperature}`` (or empty/None for samples with no candidate spans).
        backend_skew_refresh: refresh the chosen candidate's stored score.
        grad_scale_K: multiply the selection gradient by its span length.
        advantages: (bsz, response_length) optional. When given, emit the
            SELECTION-vs-APPLICATION advantage-mass split (metrics only; see below).

    Returns:
        (log_prob, old_log_prob, kl_mask, metrics) -- the first two are clones with
        the candidate overrides applied; ``kl_mask`` is ``response_mask`` with candidate
        positions zeroed; ``metrics`` is a dict of python-float scalars.

    ADVANTAGE-MASS SPLIT (``advantages`` given): answers "does the tool-call/answer
    gradient drown the candidate-selection gradient, or vice versa?" — which the ratio
    metrics above CANNOT answer, because the trainer runs one PPO update per rollout batch
    (``ppo_mini_batch_size == train_batch_size``), so every ratio is identically 1 and
    ``candidate_log_ratio_mean``/``ppo_kl``/``pg_clipfrac`` are all exactly 0 by construction.
    At ratio == 1 the surrogate's per-position gradient is ``A * grad log pi``, so the
    RELATIVE contribution of the two policies reduces to a comparison of |A| mass:

      * SELECTION = the candidate span_start positions (exactly ONE PPO term per candidate
        decision), weighted by K when ``grad_scale_K`` is on, because that flag
        multiplies the candidate-position gradient by K to undo the 1/K per-token
        spreading. So the weighted mass is what the optimizer actually seeded.
      * APPLICATION = every other loss position (the ``<tool_call>``/``<answer>``
        tokens), one PPO term per token.

    ``actor/adv_mass_selection_frac`` near 0.5 => the K-scaling achieved the intended
    balance; near 0 => application-dominated; near 1 =>
    selection-dominated. This is a proxy for gradient magnitude, not a true per-span
    ||dL/dtheta||: it ignores that the two positions have different grad-log-pi norms.
    Cheap (a few masked sums, no extra backward) and metrics-only.
    """
    bsz, R = log_prob.shape
    device = log_prob.device
    log_prob = log_prob.clone()
    old_log_prob = old_log_prob.clone()
    kl_mask = response_mask.clone()

    acc_new: list[float] = []
    acc_old: list[float] = []
    acc_kl: list[float] = []
    acc_ratio: list[float] = []
    acc_skew: list[float] = []
    # Advantage-mass split (see the docstring). `sel_mask` marks the candidate span_start
    # positions actually overridden below, so APPLICATION is the exact complement within
    # response_mask -- derived from the same spans the override used, never re-parsed.
    want_adv_split = advantages is not None
    sel_mask = torch.zeros_like(response_mask, dtype=torch.bool) if want_adv_split else None
    sel_k_weight = torch.zeros_like(response_mask, dtype=torch.float32) if want_adv_split else None

    for i in range(bsz):
        spans = spans_per_sample[i] if i < len(spans_per_sample) else None
        if not spans:
            continue
        for span in spans:
            rel_start = int(span["rel_start"])
            K = int(span["K"])
            chosen_idx = int(span["chosen_idx"])
            T = max(float(span["temperature"]), _T_FLOOR)
            all_mean_lp_old_list = span["all_mean_lp_old"]
            N = len(all_mean_lp_old_list)
            rel_end = rel_start + K

            if not (0 <= chosen_idx < N):
                logger.error("candidate override: chosen_idx %d out of [0,%d); skipping span", chosen_idx, N)
                continue
            if not (0 <= rel_start < rel_end <= R):
                # Span truncated by response_length / misaligned -> skip loudly (doc range guard).
                logger.error(
                    "candidate override: span [%d,%d) out of response range [0,%d); skipping", rel_start, rel_end, R
                )
                continue

            # ell-bar_chosen^new from the in-batch per-token log-probs (raw at T_rollout==1).
            # Read the slice BEFORE overwriting rel_start (in-place safe; spans are disjoint).
            mean_lp_new_chosen = log_prob[i, rel_start:rel_end].double().mean()  # differentiable, fp64

            all_old = torch.tensor(all_mean_lp_old_list, dtype=torch.float64, device=device)
            skew = float((mean_lp_new_chosen.detach() - all_old[chosen_idx]).item())
            if backend_skew_refresh:  # re-anchor OLD chosen entry to the in-batch recompute
                all_old = all_old.clone()
                all_old[chosen_idx] = mean_lp_new_chosen.detach()

            # Recompute the chosen candidate with gradients; hold other candidate scores fixed.
            new_vec = all_old.clone().index_copy(
                0, torch.tensor([chosen_idx], device=device), mean_lp_new_chosen.unsqueeze(0)
            )

            scaled_new = new_vec / T
            scaled_old = all_old / T
            log_pi_new = scaled_new[chosen_idx] - torch.logsumexp(scaled_new, dim=-1)  # differentiable
            log_pi_old = (scaled_old[chosen_idx] - torch.logsumexp(scaled_old, dim=-1)).detach()

            if not (torch.isfinite(log_pi_new) and torch.isfinite(log_pi_old)):
                logger.error(
                    "candidate override: non-finite log_pi (new=%s old=%s) at span [%d,%d); skipping",
                    log_pi_new, log_pi_old, rel_start, rel_end,
                )
                continue

            log_pi_new_val = float(log_pi_new.detach().item())  # forward value (unchanged by grad-scale)
            log_pi_old_val = float(log_pi_old.item())

            if grad_scale_K:  # gradient ×K, forward value identical
                log_pi_new = log_pi_new * K + log_pi_new.detach() * (1 - K)

            log_prob[i, rel_start] = log_pi_new.to(log_prob.dtype)
            old_log_prob[i, rel_start] = log_pi_old.to(old_log_prob.dtype)
            kl_mask[i, rel_start] = 0  # drop the candidate position from the KL term
            if want_adv_split:
                sel_mask[i, rel_start] = True
                # Weight = the gradient multiplier this position actually received: K under
                # The span length when enabled, else 1. Recorded here so the metric tracks the flag, not an assumption.
                sel_k_weight[i, rel_start] = float(K) if grad_scale_K else 1.0

            acc_new.append(log_pi_new_val)
            acc_old.append(log_pi_old_val)
            acc_kl.append(log_pi_old_val - log_pi_new_val)
            acc_ratio.append(log_pi_new_val - log_pi_old_val)
            acc_skew.append(skew)

    n = len(acc_kl)
    metrics: dict[str, float] = {"actor/candidate_n_spans": float(n)}
    if n > 0:
        metrics["actor/candidate_ppo_kl_mean"] = sum(acc_kl) / n
        metrics["actor/candidate_log_pi_new_chosen_mean"] = sum(acc_new) / n
        metrics["actor/candidate_log_pi_old_chosen_mean"] = sum(acc_old) / n
        metrics["actor/candidate_log_ratio_mean"] = sum(acc_ratio) / n
        metrics["actor/candidate_ratio_max"] = max(abs(x) for x in acc_ratio)
        metrics["actor/candidate_backend_skew_chosen_mean_lp"] = sum(acc_skew) / n

    if want_adv_split:
        # Detached, float32, metrics only -- must not touch the autograd graph or the loss.
        with torch.no_grad():
            adv_abs = advantages.detach().to(torch.float32).abs()
            loss_pos = response_mask.to(torch.bool)
            sel_pos = sel_mask & loss_pos                 # candidate span_start positions
            act_pos = loss_pos & (~sel_mask)              # tool_call / answer tokens
            sel_raw = float((adv_abs * sel_pos).sum())    # unweighted: 1 term per decision
            sel_wt = float((adv_abs * sel_k_weight * sel_pos).sum())   # x K under span-length scaling
            act_mass = float((adv_abs * act_pos).sum())
            n_sel = int(sel_pos.sum())
            n_act = int(act_pos.sum())
            total = sel_wt + act_mass
            metrics["actor/adv_mass_selection"] = sel_wt
            metrics["actor/adv_mass_selection_unweighted"] = sel_raw
            metrics["actor/adv_mass_application"] = act_mass
            # THE headline number: >0.5 selection-dominated, <0.5 application-dominated.
            metrics["actor/adv_mass_selection_frac"] = (sel_wt / total) if total > 0 else 0.0
            # What the split would be WITHOUT span-length scaling -- i.e. how much work grad_scale_K is doing.
            _tot_raw = sel_raw + act_mass
            metrics["actor/adv_mass_selection_frac_unscaled"] = (
                (sel_raw / _tot_raw) if _tot_raw > 0 else 0.0
            )
            metrics["actor/adv_n_selection_positions"] = float(n_sel)
            metrics["actor/adv_n_application_positions"] = float(n_act)
            # Per-position means: separates "more terms" from "bigger terms per term".
            if n_sel:
                metrics["actor/adv_abs_mean_selection"] = sel_raw / n_sel
            if n_act:
                metrics["actor/adv_abs_mean_application"] = act_mass / n_act

    return log_prob, old_log_prob, kl_mask, metrics


def has_candidate_spans(spans_per_sample: Any) -> bool:
    """True if any sample carries at least one candidate span."""
    if spans_per_sample is None:
        return False
    for spans in spans_per_sample:
        if spans:
            return True
    return False
