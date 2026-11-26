# Candidate selection and reasoning-candidate training

This module scores a finite library of tokenized reasoning candidates with the
policy model. Each candidate is wrapped in `<thinking>...</thinking>`. The policy
samples a candidate, then generates `<tool_call>...</tool_call>` or
`<answer>...</answer>`.

For candidate `i`, let `s_i` be its mean token log-probability under the current
prefix. Selection probabilities are `softmax(s / T)`. Multimodal scoring probes
the engine-side prefix length before selecting the candidate token span.

Only the first token of a selected candidate carries the reasoning-candidate loss mask.
The remaining candidate tokens have mask zero; sampled action tokens retain their
ordinary token loss. The actor computes the selected candidate's mean
log-probability and substitutes the categorical log-probability at the candidate
position. The other candidates' scores are held at their rollout values.
Backend refresh and token-span gradient scaling are configured on the actor.

Build candidates using the policy tokenizer:

```bash
python -m verl.parallel_reasoning_decoding.build_candidates \
  --library-path config/library.json \
  --tokenizer assets/models/Qwen3-VL-4B-Instruct \
  --output candidates.json
```

The training launcher builds this artifact automatically and passes its path to
both rollout and reward computation. Dataset-side header injection ensures that
training and evaluation prompts contain the candidate list and expected actions.

Files:

- `candidates.py`: validated candidate artifact loading.
- `candidate_score.py`: teacher-forced scoring and categorical sampling.
- `transports.py`: training engine request adapter.
- `candidate_ppo_override.py`: candidate-position loss transformation.
- `pseudo_prompt.py`: candidate headers and library loading.
- `metrics.py`: candidate-choice metrics.

Copyright and license notices are retained in the source files.
