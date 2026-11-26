# Selection-Based Structured Reasoning: Toward Efficient Multimodal Search Agents

<div align="center">
<a href="https://zfy0314.github.io/ssr-webpage/">
  <img src="https://img.shields.io/badge/-HomePage-black?logo=github" alt="homepage">
</a> &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; <a href="https://arxiv.org/abs/2610.01892">
  <img src="https://img.shields.io/badge/ArXiv-SSR-brown?logo=arxiv" alt="Paper">
</a>
</div>

Unofficial inference and training code for **Selection-Based Structured Reasoning (SSR)**.
SSR scores reusable reasoning candidates in parallel, selects one, and injects
its text into the model context before generating a tool call or answer.

## Release Timeline

- [x] Inference code, reasoning library, prompts, and tool harness.
- [x] Training code with an eight-H100 configuration, checkpointing, and validation.
- [ ] 4B model weights — tentative: Jan 2027.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`src/ssr/`](src/ssr/) | Inference controller, reasoning library, prompts, and search tools. |
| [`examples/`](examples/) | Inputs for the inference demo. |
| [`training/`](training/) | Training launcher, configuration, locked environments, and bundled runtime. |
| [`tests/`](tests/) | Inference tests. Training tests live in [`training/tests/`](training/tests/). |

## Inference installation

Requires Linux, an NVIDIA GPU, and Python 3.12. The inference dependencies pin
SGLang 0.5.6, PyTorch 2.9.1, and Transformers 4.57.1.

```bash
git clone https://github.com/zfy0314/ssr-unofficial.git
cd ssr-unofficial
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[inference]'
```

## Inference Demo

The main purpose of this demo is to showcase SSR's inference efficiency and procedure using parallel reasoning decoding.
It uses the public Qwen3-VL-4B-Instruct checkpoint to score reusable reasoning candidates in parallel, select one, and inject its text before generating a tool call or answer. 
We hope this concrete example can help the community to adopt the SSR idea to their own agent pipeline.

The example uses [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct),
which downloads automatically on first use. To download it in advance:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-4B-Instruct', local_dir='checkpoints/Qwen3-VL-4B-Instruct')"
```

The bundled example asks:

> What is the title of the exhibition that will be hosted at this location on how
> people are experiencing profound disruption?

```bash
export SERPAPI_API_KEY='your-serpapi-key'
CUDA_VISIBLE_DEVICES=0 ssr-infer \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --input-jsonl examples/teaser-exhibition.jsonl \
  --tools live --search-results 5 \
  --max-turns 4 --max-new-tokens 1024 \
  --profiling --output outputs/exhibition
```

| Flag | Purpose |
| --- | --- |
| `--model` | Hugging Face model ID or checkpoint directory. |
| `--input-jsonl` | Image/question pairs, one JSON object per line. |
| `--image`, `--question` | Single-input alternative to JSONL. |
| `--tools` | `live` (default), crop-only `local`, or emit-only `none`. |
| `--max-turns`, `--max-new-tokens` | Turn limit and action-token limit per turn. |
| `--alpha`, `--tau` | Score normalization and candidate-selection temperature. |
| `--temperature`, `--top-p`, `--top-k` | Action-token sampling controls. |
| `--num-samples`, `--seed` | Repeat count and random seed. |
| `--search-results` | Maximum search results returned. |
| `--summarizer-url`, `--summarizer-model` | Optional page-summary LLM endpoint and model. |
| `--image-results`, `--cache` | Image-result manifest and cache directory. |
| `--library`, `--system-prompt` | Override reasoning candidates or prompt. |
| `--context-length`, `--mem-fraction-static`, `--vlm-cache-size-mb` | Context and GPU/cache limits. |
| `--port`, `--attention-backend` | Engine port and optional attention backend. |
| `--offline`, `--dry-run` | Use local weights only, or validate without inference. |
| `--profiling`, `--output` | Print trajectory totals; choose a new output directory. |

Use `ssr-infer --help` for all options.

### Connection to the pseudocode

[`SSR.infer`](src/ssr/inference.py) implements the loop in
[Algorithm 1](https://zfy0314.github.io/ssr-webpage/#algorithm-1). The same model
scores reasoning candidates and generates the subsequent action; selection does
not require a separate classifier.

| Pseudocode step | Implementation |
| --- | --- |
| Build history `h` and candidate library `R` | `SearchHarness.initial_context` formats the image/question; `tokenize_library` prepares the full candidate texts. |
| Score `h + r_i` to obtain `S_i` | `SSR.infer` submits a batched prefill with `max_new_tokens=0`; `candidate_scores` computes length-normalized token log-likelihoods. |
| Select candidate `i_t` | `select_reasoning` chooses the first maximum at `tau=0`, or samples from `softmax(S/tau)`. |
| Inject `z_t`, then generate `a_t` | `SSR.infer` appends the complete selected reasoning to `h` and generates the action with separate sampling settings `eta`. |
| Execute the tool and update history | `SearchHarness.execute` returns an observation, which is appended before the next selection. |

Because each candidate's text is already known, its token positions can be scored
in parallel with causal attention, and candidates can be batched together. The
shared history's KV cache is reused across candidates. Only the subsequent action
is autoregressively generated.

The implementation adds an explicit shared multimodal prefill before candidate
scoring to populate image embeddings and separate prefill timing. The engine owns
the KV cache; the controller passes token sequences and media references. This
extra prefill follows the pseudocode's scoring and selection rules.

### Text and image search

**Text search** uses SerpAPI and returns titles, URLs, and snippets. Export
`SERPAPI_API_KEY` (`SERP_API_KEY` also works). An optional chat-completions endpoint
specified by `--summarizer-url` and `--summarizer-model` summarizes fetched pages;
otherwise the snippets are returned. No summarizer weights are bundled.

**Image search currently replays cached results.** The
[manifest](src/ssr/assets/teaser/search_results.json) contains the input image's
SHA-256, retrieval date, titles, URLs, and thumbnail filenames. Thumbnails are
bundled beside it. The input hash must match; `--image-results` selects another
recorded manifest. Text-search responses are also cached to avoid repeated calls.

To add live SerpAPI reverse-image search, replace `SerpTools.image_search` in
[`src/ssr/tools.py`](src/ssr/tools.py). Its docstring describes the result format
and the existing request/cache helpers to reuse.

## Training

The [training guide](training/README.md) covers installation, data staging,
sampling, checkpoint recovery, validation, and profiling. The default
[configuration](training/config/h100-8gpu.json) trains Qwen3-VL-4B-Instruct with
64 questions × 8 rollouts per batch, learning rate `1e-5`, and 60 optimizer steps.
The vision encoder and merger are frozen.

The current code release provides a **minimal trainable configuration** on one
Linux node with **eight H100 80 GB GPUs**. It requires a CUDA 12.8 development
toolkit, `uv`, and the build dependencies listed in the training guide.

For larger-scale training, the recommended layout is **16 rollout workers across
two eight-GPU nodes**, with a dedicated infrastructure node hosting the FAISS
Wikipedia index, judge, and summarizer. See the
[SenseNova-MARS multi-node training instructions](https://github.com/OpenSenseNova/SenseNova-MARS/blob/main/README.md#multi-node-training)
for configuring training across multiple GPU nodes.

GPU placement for this release's single-node configuration is:

| GPUs | Role |
| --- | --- |
| 0–3 | Four-rank FSDP actor, alternating with two TP2 rollout engines. |
| 0 | GPU Wikipedia index and E5 retrieval encoder, colocated with the actor. |
| 4–5 | Qwen3-32B text summarizer, TP2. |
| 6–7 | Qwen3-VL-32B judge, TP2. |

From the repository root on the training server:

```bash
cd training
bash scripts/setup.sh --cuda-arch 90
uv run --locked python scripts/download_assets.py
uv run --locked python scripts/check_assets.py

# Configure WANDB_API_KEY and optional WANDB_ENTITY as described in the training guide.
python3 scripts/train.py --run runs/ssr-h100-60
```

See [W&B configuration](training/README.md#wb-configuration) for credential setup,
project/team selection, and online, offline, or disabled logging.

The training environment is managed separately from the inference environment.
Run training commands inside `training/`; its lockfile pins SGLang 0.5.6,
PyTorch 2.9.1, Transformers 4.57.3, and FlashAttention 2.8.3. The root inference
package installation does not install the training dependencies.

To validate configuration without starting engines, or run a two-step smoke
test before a full run:

```bash
python3 scripts/train.py --run runs/config-check --dry-run
python3 scripts/train.py --run runs/ssr-h100-smoke --steps 2
```

Resume the latest full checkpoint with:

```bash
python3 scripts/train.py --run runs/ssr-h100-60 --resume
```

Full checkpoints with optimizer state are saved every five steps, retaining the
latest; weights-only exports are retained every twenty steps. Held-out validation
runs every ten steps and at the final step on 667 questions. W&B and local logs
record training metrics, phase timings, token usage, and GPU memory/utilization.
Generated assets, environments, checkpoints, and logs stay under `training/` and
are excluded from version control.

## Attribution and license

Project-authored code is [MIT licensed](LICENSE). SenseNova-MARS attribution is retained for
the bundled prompts and preprocessing; see [third-party notices](THIRD_PARTY_NOTICES.md).
The runtime uses SGLang, Transformers, and Qwen3-VL. Model weights and third-party
search thumbnails retain their own licenses and rights.
Bundled training components retain their individual licenses; see
[`training/THIRD_PARTY.md`](training/THIRD_PARTY.md).

Training and inference share dependency-light primitives in `src/ssr/common/`:
reasoning-library loading, prompt descriptions, candidate tokenization, image
geometry, hashing, and atomic writes. Engine lifecycles and sampling streams
remain specific to each pipeline.
