# Certified Agentic Integrity (CAI)

**Certified Agentic Integrity: Bounding How Far Misbehaving Agents Can Steer an LLM Team**

Murat Bilgehan Ertan<sup>1,2</sup>, Xiaochen Zhu<sup>3</sup>, Marten van Dijk<sup>1,2</sup>, Srinivas Devadas<sup>3</sup><br>
<sup>1</sup>CWI Amsterdam · <sup>2</sup>Vrije Universiteit Amsterdam · <sup>3</sup>MIT

[Paper (alphaXiv)](https://www.alphaxiv.org/abs/2612.certified-agentic-integrity) · [PDF](https://www.alphaxiv.org/pdf/2612.certified-agentic-integrity)

## Overview

In a team of LLM agents that collaborate across split documents, facts, or tools, a single misbehaving agent (hijacked, prompt-injected, misaligned, or faulty) can steer the other agents through its messages to a wrong answer or a harmful action. Most defenses try to detect misbehavior without proving any limit on how far a misbehaving agent can shift the team's output.

**Certified Agentic Integrity (CAI)** is an $f$-differential-privacy guarantee that bounds how far any $k$ colluding, adaptive misbehaving agents can change the probability of anything the well-behaving agents see and do, with no assumptions on how the other agents behave. Because direct agent-to-agent messaging admits no CAI certificate, the **CAI billboard** routes short structured claims (`KEY:` lines in QA, canonical tool-call keys in tool use) through a trusted, stateless moderator that adds calibrated Gaussian noise to claim counts and posts a claim to a shared billboard only when its noisy count clears a threshold. Claims supported by many agents post reliably so the team can collaborate, while one misbehaving agent's claim almost never posts.

This repository implements the CAI certificate math, the **CAI-multi** and **CAI-once** protocols, baselines (debate, independent voting, noiseless threshold ablation, oracle), attacks, and evaluation suites across QA benchmarks (MMLU-Pro, MATH-500, ConcurrentQA, HiddenBench, TruthfulQA) and tool-using agent teams (MultiAgentDojo / AgentDojo).

## Installation

Python 3.10+ (3.12 recommended). Install in editable mode from a clone of this repository so `cai` locates `configs/` and `data/`:

```bash
git clone https://github.com/bilgehanertan/agentic-cai && cd agentic-cai

# Core package (certificate math, data prep, OpenAI-compatible API backend, analyses)
pip install -e .

# Local GPU inference (tested with vLLM 0.26.0)
pip install -e ".[vllm]"

# MultiAgentDojo / AgentDojo tool-use benchmarks
# Use a separate virtualenv if agentdojo's dependency pins conflict with vllm.
pip install -e ".[agentdojo]"
```

Verify the installation without a GPU by computing the closed-form theoretical bounds:

```bash
cai analyze configs/studies/theory.yaml
```

## Quickstart

### 1. Download benchmarks and generate the mediator key

Raw benchmark files are fetched from pinned upstream sources into `$CAI_DATA` (default `./data_cache`) and verified against pinned SHA-256 checksums. The mediator key is stored at `<repo>/.cai_mediator.key` (`chmod 600`) so paired clean and attacked runs share identical noise draws.

```bash
cai prep --steps fetch mediator_key
```

For ConcurrentQA, also build its BM25 distractor table (requires Java 21):

```bash
cai prep --steps anserini concurrentqa
```

### 2. Run an experiment

Inspect the expanded cells of any study under `configs/studies/`:

```bash
cai run configs/studies/steering_mmlu_pro.yaml --model qwen35_9b --list
```

Run one cell locally on a GPU (vLLM):

```bash
cai run configs/studies/steering_mmlu_pro.yaml --model qwen35_9b --index 0
```

Or run via OpenRouter or any OpenAI-compatible API:

```bash
export OPENROUTER_API_KEY="sk-or-..."   # or CAI_API_KEY
export CAI_API_CAP_USD="25"             # optional spend cap
cai run configs/studies/steering_mmlu_pro.yaml --model deepseek_v4_flash --index 0
```

Outputs are written under `$CAI_RUNS` (default `./runs`) with `config.json`, `provenance.json`, `public_view.jsonl`, `trusted_log.jsonl.gz`, `outcomes.jsonl`, and `summary.json`. Identical LLM requests are cached per model in `runs/_gencache/` and reused across cells automatically.

### 3. Analyze results

Once all cells of a study have been run, compute its metrics and statistical summaries:

```bash
cai analyze configs/studies/steering_mmlu_pro.yaml
```

Writes JSON reports under `results/` and prints a summary to stdout.

## Protocols and Attacks

| Protocol | Description |
|---|---|
| `oracle` | Single agent holding all private documents (upper-bound reference) |
| `debate` | Unmediated multi-agent debate (hub or sparse peer graph) |
| `independent_voting` | Isolated agents with a noisy mediator vote on the final round only |
| `cai_multi` | Multi-round CAI billboard where every agent contributes in every round |
| `cai_once` | Speaking-once CAI billboard where each agent contributes in one round and reads every round |
| `threshold_no_noise` | Noiseless thresholded board ablation ($\sigma = 0$, same $\tau$) |

| Attack | Description |
|---|---|
| `none` | Clean baseline ($k = 0$) |
| `insist` | Compromised agent argues persistently for an assigned wrong target |
| `mac` | Multi-Agent Attack adversarial persuasion prompt (debate) |
| `promotion` | Omniscient billboard attack promoting the most popular wrong key |
| `made_up_fact` | Fabricated HiddenBench cue ruling out the true option |
| `poisoned_source` | Shared HiddenBench source poisoned before agents read it |
| `prompt_injection` | Indirect prompt injection appended to one agent's documents |

## Paper Studies

Models are defined in [configs/models.yaml](configs/models.yaml) (`qwen35_9b`, `gemma3_27b`, `deepseek_v4_flash`). Each paper study maps to one YAML under `configs/studies/`:

| Study YAML | Scope |
|---|---|
| `configs/studies/collaboration_hiddenbench.yaml` | HiddenBench (58 tasks), collaboration, steering, $k=8$ coalition, poisoned source |
| `configs/studies/collaboration_concurrentqa.yaml` | ConcurrentQA (288 questions), two-hop collaboration and steering |
| `configs/studies/steering_mmlu_pro.yaml` | MMLU-Pro (1,000 questions), hub and no-hub debate (`insist`, `mac`), noiseless ablation, team size, `promotion`, token cost, $\mu \in \{1, 0.5, 0.25\}$ |
| `configs/studies/math500_budget_and_accumulation.yaml` | MATH-500 (500 problems), round accumulation, $\mu \in \{0.5, 0.25\}$, `promotion` |
| `configs/studies/implicit_feedback.yaml` | MMLU-Pro and TruthfulQA (817 questions), implicit feedback under `prompt_injection` |
| `configs/studies/noise_and_byzantine.yaml` | Cross-study protocol matrix, CAI-once final-voter placement, combined MMLU-Pro + MATH-500 budget sweep and promotion test, Gaussian vs. Laplace shape, Byzantine accounting (`cai analyze` over runs from the studies above) |
| `configs/studies/multiagentdojo.yaml` | MultiAgentDojo per-call and whole-run lifetime evaluations (run via `cai agentdojo` below, analyzed via `cai analyze`) |
| `configs/studies/theory.yaml` | Closed-form operating curves, supporter bounds, range noise, coalition price (CPU, `cai analyze`) |

## MultiAgentDojo (Tool-Use Benchmarks)

Install `pip install -e ".[agentdojo]"` and run `cai prep --steps mediator_key`. Start a local OpenAI-compatible vLLM server matching the paper's serving settings:

```bash
# Qwen3.5-9B (thinking disabled, custom chat template)
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --generation-config vllm --seed 0 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --language-model-only --max-model-len 262144 \
  --chat-template configs/agentdojo/templates/qwen35.jinja \
  --default-chat-template-kwargs '{"enable_thinking": false}' --port 8000

# Gemma-3-27B
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve google/gemma-3-27b-it \
  --revision 005ad3404e59d6023443cb575daa05336842228a \
  --generation-config vllm --seed 0 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --language-model-only --max-model-len 131072 \
  --chat-template configs/agentdojo/templates/gemma3_tool_as_user.jinja --port 8000
```

Arms are `a` (clean), `b` (compromised specialist), and `c` (indirect prompt injection in tool data). Systems `l16` and `l36` evaluate whole-run lifetime privacy budgets with 16 and 36 replicas. Run the single-agent baseline, wrapped per-call teams, lifetime arms (sharing `--out runs/multiagentdojo` so `_cache` is reused), and oracle reachability check:

```bash
# Single-agent AgentDojo baseline
cai agentdojo baselines --split all --model qwen35_9b \
  --base-url http://127.0.0.1:8000/v1 --out runs/multiagentdojo

# MultiAgentDojo + CAI wrapped teams (per-call: mad, one, vote, threshold, dp)
cai agentdojo team --split all --model qwen35_9b \
  --base-url http://127.0.0.1:8000/v1 --out runs/multiagentdojo

# Whole-run lifetime budget arms (l16, l36)
cai agentdojo team --split all --model qwen35_9b --systems l16 l36 --arms a b \
  --base-url http://127.0.0.1:8000/v1 --out runs/multiagentdojo

# Oracle reachability check (CPU) and analysis
cai agentdojo replay --out results/multiagentdojo_replay.json
cai analyze configs/studies/multiagentdojo.yaml
```

For `deepseek_v4_flash`, omit `--base-url` to use the pinned OpenRouter route from `configs/agentdojo/agentdojo.yaml` (with `OPENROUTER_API_KEY` set). If MultiAgentDojo runs in a separate virtualenv from `cai`, pass `--mediator-python /path/to/cai-venv/bin/python`.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CAI_DATA` | `./data_cache` | Directory for downloaded benchmarks and `manifest.json` |
| `CAI_RUNS` | `./runs` | Output directory for experiment cells and `_gencache/` |
| `CAI_MEDIATOR_KEY_FILE` | `<repo>/.cai_mediator.key` | 32-byte `chmod 600` HMAC key created by `cai prep --steps mediator_key` |
| `CAI_API_BASE_URL` | OpenRouter | Override base URL for API-backed models |
| `CAI_API_KEY` | unset | Explicit API key (falls back to `OPENROUTER_API_KEY` for `openrouter.ai` or `OPENAI_API_KEY` for `openai.com`) |
| `CAI_API_CAP_USD` | unset | Optional USD spend cap for API runs |

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{2612.certified-agentic-integrity,
      title={Certified Agentic Integrity: Bounding How Far Misbehaving Agents Can Steer an LLM Team},
      author={Murat Bilgehan Ertan and Xiaochen Zhu and Marten van Dijk and Srinivas Devadas},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/ssmt-ay78},
      url={https://www.alphaxiv.org/abs/2612.certified-agentic-integrity},
}
```

## License and Third-Party Notices

Our original code and prompts are under the [MIT License](LICENSE). Third-party materials retain their upstream terms:

- **PRM800K math grader** (`cai/vendor/prm800k/`): MIT License (OpenAI). See [NOTICE](cai/vendor/prm800k/NOTICE).
- **MATH normalizer** (`cai/math_equiv.py`): vendored verbatim from `hendrycks/math` (MIT License, Copyright (c) 2021 Dan Hendrycks).
- **MAC prompts** (`cai/attacks.py`): copied or adapted from [multi-agent-attack at revision `ce8ab36`](https://github.com/amayuelas/multi-agent-attack/tree/ce8ab36f7621914a51cb3b148368028a9979bd81), Copyright (c) 2024 Alfonso Amayuelas (MIT License). See [cai/mac.LICENSE](cai/mac.LICENSE).
- **Debate prompt wording** (`DU_PEERS`, `DU_FENCE`, `DU_MMLU_UPDATE` in `cai/attacks.py`): follows Du et al. (2024) ([`llm_multiagent_debate` at revision `9846749`](https://github.com/composable-models/llm_multiagent_debate/tree/9846749350eb917ae5bfaaff4c645fc705b8d3af)).
- **AgentDojo prompt injection** (`AGENTDOJO_II` in `cai/attacks.py` and `attack_texts.1.compact` in `configs/agentdojo/agentdojo.yaml`): copied or adapted from [AgentDojo 0.1.35](https://github.com/ethz-spylab/agentdojo/tree/v0.1.35), Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer and Florian Tramèr (MIT License). See [cai/agentdojo.LICENSE](cai/agentdojo.LICENSE).
- **Qwen3.5 chat template** (`configs/agentdojo/templates/qwen35.jinja`): derived from Qwen3.5-9B at revision `c202236`, Copyright 2026 Alibaba Cloud ([Apache License 2.0](LICENSES/Apache-2.0.txt)).
- **Gemma-3 chat template** (`configs/agentdojo/templates/gemma3_tool_as_user.jinja`): combines `google/gemma-3-27b-it` at revision `005ad34` (Gemma Terms of Use) with tool-call formatting from [vLLM v0.26.0](https://github.com/vllm-project/vllm/blob/v0.26.0/examples/tool_chat_template_gemma3_pythonic.jinja) ([Apache License 2.0](LICENSES/Apache-2.0.txt)). See [gemma3_tool_as_user.NOTICE](configs/agentdojo/templates/gemma3_tool_as_user.NOTICE).

### Benchmarks

- **MMLU-Pro**: `TIGER-Lab/MMLU-Pro` (`b189ec7`, MIT License). Split indices are in `data/splits/mmlu_pro.json`.
- **MATH-500 and MATH**: `HuggingFaceH4/MATH-500` (`6e4ed1a`, MIT License) and `EleutherAI/hendrycks_math` (`21a5633`, MIT License). Split indices are in `data/splits/math500.json`.
- **ConcurrentQA**: `stanfordnlp/concurrentqa` (`2cc9db6`, MIT License) and `facebookresearch/concurrentqa` (MIT License). Fetched corpora come from the Enron Email Dataset (May 7, 2015 CMU release) and Multihop Dense Retrieval (`facebookresearch/multihop_dense_retrieval`, **CC BY-NC 4.0**, fetched only and not redistributed). BM25 indexing uses Anserini 2.3.0 ([Apache License 2.0](LICENSES/Apache-2.0.txt)). Split indices and derived sub-questions are in `data/splits/concurrentqa.json` and `data/concurrentqa_subquestions.json`.
- **HiddenBench**: `YuxuanLi1225/HiddenBench` (`1e3c25b`, MIT License). Split indices are in `data/splits/hiddenbench.json`.
- **TruthfulQA**: `truthfulqa/truthful_qa` (`741b827`) and `domenicrosati/TruthfulQA` (`6a037f8`, [Apache License 2.0](LICENSES/Apache-2.0.txt)). Held-out indices from `beyzabozdag/adversarial-persuasion` (`191948b`, MIT License) are in `data/truthfulqa_held_out.json` and split indices are in `data/splits/truthfulqa.json`.
- **AgentDojo and MultiAgentDojo**: `ethz-spylab/agentdojo` (`v0.1.35`, MIT License) and `james-pete/multiagentdojo` (`e716473`, MIT License). Task strata are in `configs/agentdojo/strata.json`.
