# SSR training

Train a Qwen3-VL-4B image-and-tool policy with group-relative policy optimization.
Before each action, the policy samples one of six reasoning candidates. It then
samples a tool call or an answer. Text search retrieves Wikipedia passages and
summarizes them with Qwen3-32B; Qwen3-VL-32B judges open-ended answers.

This directory contains the training project. From the repository root, run
`cd training` before the commands below. Inference usage is documented in the
[repository README](../README.md). Training has its own `uv` environment and
lockfile; installing the root inference package does not install this environment.

## Directory layout

| Path | Contents |
| --- | --- |
| `scripts/` | Setup, asset download/checks, and training entry point. |
| `config/` | GPU placement, training recipe, dataset manifests, tools, and candidate library. |
| `ssr_mars/` | Training orchestration, search service, logical gradient reduction, and checkpoint utilities. |
| `vendor/` | Bundled training runtime and summary adapter with retained licenses. |
| `retriever/` | Separate locked environment for GPU FAISS. |
| `tests/` | Configuration, retrieval, GPU monitoring, checkpoint, and gradient regression tests. |

Downloaded assets, environments, caches, and run outputs are created locally and
are excluded from version control. Relative configuration paths resolve against
this training directory; paths inside dataset manifests resolve against the
manifest's directory.

## Hardware and placement

The default profile requires one Linux node with eight H100 80 GB GPUs, a CUDA
12.8 development toolkit, and enough host RAM and disk for the models, dataset,
Wikipedia index, and checkpoints. A fast interconnect between the GPUs is
recommended. The launcher checks the GPU model and capacity before starting.

| Physical GPUs | Role |
|---|---|
| 0–3 | Four-rank FSDP actor; two TP2 rollout servers on the same GPUs |
| 0 | GPU FAISS index and E5 query encoder, colocated with the actor |
| 4–5 | Persistent Qwen3-32B summarizer, TP2 |
| 6–7 | Persistent Qwen3-VL-32B judge, TP2 |

Actor updates use FSDP1, Ulysses sequence parallelism of two, FlashAttention-2
with padding removed, and FlashAttention-2 vision attention. The visual encoder and merger
are frozen. Language parameters are trained in BF16 with GPU-resident AdamW
state. Parameter, optimizer, and activation offloading are disabled. Rollout
servers use FlashAttention-3 for language and vision attention. They release
inference allocations for actor updates and receive the updated weights before
the next rollout phase. The summarizer and judge remain resident throughout.

Device assignments and service ports are configurable in
[`config/h100-8gpu.json`](config/h100-8gpu.json). The eight model-device assignments
must be distinct; the retriever must use one of the four actor devices. Do not
point two concurrent jobs at the same GPUs or service ports.

## Installation

Install `uv`, a C++ compiler, CMake, SWIG, Git, and OpenBLAS development libraries.
Make `nvcc` available on `PATH`, then run from this directory:

```bash
bash scripts/setup.sh --cuda-arch 90
```

The main environment uses Python 3.12, PyTorch 2.9.1, SGLang 0.5.6,
Transformers 4.57.3, and FlashAttention 2.8.3. The lockfile includes explicit
Transformers and cuDNN overrides. FlashAttention is built against the selected
PyTorch version. GPU FAISS is built from a pinned source revision in a separate
Python 3.10 environment. Set `MAX_JOBS=4` if compiling extensions exhausts host
memory. Reinstall the vendored package after editing its source:

```bash
uv sync --locked --reinstall-package verl
```

The models and data are separate downloads, with their respective licenses:

```bash
uv run --locked python scripts/download_assets.py
uv run --locked python scripts/check_assets.py
```

The downloader stages Qwen3-VL-4B-Instruct, Qwen3-32B,
Qwen3-VL-32B-Instruct, E5-large-v2, and the public
[dataset collection](https://huggingface.co/datasets/sensenova/SenseNova-MARS-Data).
It extracts training and validation images and keeps model revisions pinned. To
add just the validation datasets to an existing installation, run:

```bash
uv run --locked python scripts/download_assets.py --only validation
```

You can instead edit model and data paths in the configuration. Relative paths are resolved
against this directory; dataset paths are relative to the manifest.

## Run training

### W&B configuration

Set `WANDB_API_KEY` in the controller environment before launching. For example,
in Bash, read it without echoing it or putting the key itself in shell history:

```bash
read -r -s -p 'W&B API key: ' WANDB_API_KEY
printf '\n'
export WANDB_API_KEY
# Optional: select your W&B user or team; otherwise W&B uses your default entity.
export WANDB_ENTITY='your-wandb-user-or-team'
```

The key is not written to the training configuration or passed to the summarizer,
judge, or retrieval processes. It is available to the trainer and its Ray workers.
Do not put credentials in source files or configuration JSON.

In `config/h100-8gpu.json`, set `wandb_project` (default: `ssr-training`) and
`wandb_mode`: `online` uploads metrics, `offline` retains them locally for later
sync, and `disabled` turns W&B off. These configuration values control the launcher;
use the JSON setting rather than `WANDB_MODE` to change the logging mode.
The run directory name becomes the W&B run name. The launcher saves a generated
run ID in `wandb-id.txt` inside the run directory and reuses it on resume.

If online initialization fails, the logger attempts offline logging and reports
the fallback. Run directories and W&B output are ignored by Git.

### Launch

```bash
python scripts/train.py --run runs/ssr-h100-60
```

The defaults are 64 questions × 8 trajectories, learning rate `1e-5`, and 60
optimizer steps. The global batch size does not change with engine concurrency.
A configuration-only check does not start services or load model weights:

```bash
python scripts/train.py --run runs/config-check --dry-run
```

A short end-to-end run uses the same recipe:

```bash
python scripts/train.py --run runs/ssr-h100-smoke --steps 2
```

Use `--detach` to write the controller output under `logs/` and run in the
background. The launcher prints the PID and log path. Submission is not a
successful training iteration; inspect `status.json` and `trainer.log`.

Resume the latest full checkpoint in the same run directory:

```bash
python scripts/train.py --run runs/ssr-h100-60 --resume
```

A run lock prevents concurrent controllers from writing the same directory.
Changing the recipe on resume is rejected. A run that already reached its target
step is not resumed. Services are checked for liveness, and a service failure
stops the controller and its owned process groups. Other jobs are not terminated.

## Sampling, retrieval, and loss

The training data loader uses a PyTorch `RandomSampler` with a dedicated
generator in its default initial state. Its state is checkpointed. Candidate selection uses
a persistent categorical RNG in each of 64 rollout workers. Training action
requests omit an explicit per-request seed and use temperature 1, top-p 1,
top-k −1, and presence penalty 1.5. Candidate/action headers are included in the
dataset's tokenized prompt.

The loss is GRPO with a 0.4 format bonus and a 0.1 action-faithfulness bonus,
token-mean aggregation, clipping bounds 0.2/0.28, no KL penalty, and one optimizer
update per batch. Length balancing creates 16 logical partitions, joined in
pairs for sequence parallelism. Logical microbatches have a 32,768-token budget.
They are assigned intact to the two physical sequence-parallel groups. For each
logical backward slot, four waves cover all sixteen logical ranks. Losses use
their logical group's row count; FSDP reduce-scatter combines each wave in FP32,
and a per-layer FP32 shard buffer combines the waves before one BF16 gradient
accumulation. Gradient clipping and the optimizer step run only after every slot
is complete. The temporary buffers stay on GPU and require approximately four
bytes per locally sharded parameter (about 4 GB per actor GPU for a 4B model).
Floating-point collective ordering still depends on the physical topology.

Duplicate search queries within a question's trajectory group share retrieved
passages. Cache keys include the query, group, index, encoder, precision, query
length, and top-k setting. Failed lookups can be retried. Each tool call generates
its own per-passage summaries and final summary; generated summaries are never
shared across trajectories. Summary generation uses temperature 0.6, top-p 0.95,
top-k 20, a 30,000-character content limit, and at most 12,288 output tokens.
The text model runs with thinking disabled. The E5 encoder uses FP16 and a
256-token query limit. Tool responses use middle truncation at 8,192 units in
the tool loop. The policy context is 32,768 tokens, with 16,384-token prompt and
response budgets.

Search continues with available document summaries when an individual document
fails, and still attempts the final summary when every document summary fails.
An empty retrieval returns a no-results observation directly. A failed final
summary is an infrastructure error and follows the tool retry path. Summary
requests use a 300-second timeout, the OpenAI SDK's default retries, and up to
three application attempts with a one-second pause between failed attempts.
The tool's search-request timeout is also 300 seconds.

Requests use online SGLang servers and their built-in multimodal and prefix
caches. The training path does not use a separate pixel cache. CUDA graphs and
chunked prefill remain enabled, with SGLang selecting the graph batch sizes.
Both auxiliary TP2 services use NCCL collectives with custom all-reduce disabled.
The summarizer admits 12 concurrent requests; the judge server admits 16.
SGLang sizes each KV pool from available memory and its configured static memory
fraction (0.55 for summaries, 0.60 for judging); no explicit KV token cap is set.
The judge's multimodal cache is 8,192 MB. Infrastructure-failed trajectories are excluded
from the loss; the judge must meet a 95% success threshold. Non-finite optimizer
updates are skipped by the actor.

## Checkpoints and monitoring

Full checkpoints contain model shards, optimizer and scheduler state, data-loader
state, and rollout-worker RNG state. They are saved every five steps and at the
final step. A checkpoint is published as latest only after its complete bundle
is written; the previous completed checkpoint is then removed. Weights without
optimizer state are retained every twenty steps under `weights/step-N/`.
Resume reuses the saved W&B run ID and checks all four ranks' checkpoint shards
before starting the services.

Evaluation runs every ten steps and at the final step on the full held-out
manifest in `config/validation-manifest.json`: 171 MMSearch questions, 305
HR-MMSearch questions, and 191 V*Bench questions. It uses one sampled trajectory
per question, temperature 0.7, top-p 0.8, top-k 20, seed 3407, and presence penalty
1.5. Validation uses the local search and judge services, the dataset-specific
correctness rewards, and the configured format reward. The loader preserves
dataset order and evaluates all 667 questions without subsampling; padding rows
are removed before metrics are computed. Validation uses the persistent workers
and advances their random streams. Missing validation assets stop startup before
GPU services are launched.

Each run contains:

- `settings.json`, `trainer.yaml`, and `source-manifest.json`: configuration and source identity.
- `trainer.log`, `summary.log`, `judge.log`, `retriever.log`, `search.log`: component logs.
- `gpu-samples.jsonl`: process VRAM and device utilization samples.
- `search-events.jsonl`: summary token counts and finish reasons.
- `summary-kv-samples.jsonl`, `judge-kv-samples.jsonl`: scheduler KV usage and queue sizes.
- `checkpoints/`: the latest complete resumable checkpoint.
- `weights/`: permanent Hugging Face model exports.
- `status.json`: starting, running, complete, or error state.

W&B also records per-step token counts, KV occupancy, GPU VRAM/utilization,
actor statistics, and phase timings. Steps that include evaluation include its
service usage in these resource metrics.

## Tests

CPU tests cover configuration, request deduplication, independent summaries,
partial failures and retries, validation assets, logical loss/gradient weighting,
four-process FSDP reduction, RNG restoration, and checkpoint retention:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=../src:.:vendor/verl:vendor/native-summary \
  uv run --locked python -m unittest discover -s tests -v
```

Before a long run on a new installation, run the two-step smoke command and
inspect both optimizer updates, service errors, GPU peaks, and the full checkpoint.

## Licenses

See [`THIRD_PARTY.md`](THIRD_PARTY.md) and the retained license files for bundled
components. Model weights and datasets are not included in the source package.

## Runtime safeguards

Setup applies two source-verified fixes to the pinned SGLang 0.5.6 installation:
input-logprob token IDs are clamped to the vocabulary, and image placeholders
are offset above the Qwen vocabulary. Startup rejects missing fixes or unexpected
source changes. Run setup again after reinstalling SGLang.

The actor checks its effective vision attention backend after loading. Dataset
splits are supplied explicitly by the trainer, independently of manifest filenames.
Auxiliary services can restart at most six times per service per launch; judge
clients allow 30 SDK retries. Both limits are configurable using
`aux_restart_limit` and `judge_max_retries`. Exhausting recovery stops the run.
GPU failures still require investigation; recovery does not guarantee identical
trajectories after a restart.

Shared library, prompt-formatting, tokenization, image geometry, and file utilities
live in `../src/ssr/common`. Keep the repository layout intact when deploying.
The launcher places this directory's parent package on all worker import paths.

## Code terminology

The decoding package is `verl.parallel_reasoning_decoding`; its rollout configuration
is `actor_rollout_ref.rollout.parallel_reasoning_decoding`. The agent is registered
as `ssr_tool_agent`. Selection metadata uses `candidate_picks` and
`reasoning_candidate_spans`, and selection metrics use the `candidate/` namespace.
Runtime selection controls use the `SSR_` prefix. The model-facing templates and
output delimiters are fixed assets, tested independently from these code names.

## Runtime components

Each question produces independent sampled trajectories. Every turn scores the
reasoning candidates serially after a fresh multimodal prefix probe, samples one,
and then samples its action. The actor updates the candidate choice and action
tokens using the recorded trajectory masks. Retrieval results are shared within
a question group; summaries are sampled independently for each rollout.

The vendored `verl/experimental/agent_loop` and `verl/experimental/reward`
packages contain the agent dispatch and asynchronous reward workers used by this
pipeline. They are required runtime dependencies. The H100 launcher manages the
external summarizer and judge services.
