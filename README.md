# memory-bench

A benchmark that compares long-term memory systems for AI agents under the same conditions: same conversations, same questions, same judge, with latency, tokens and cost tracked along the way.

> **Status:** work in progress. This is a snapshot of the code I run, not a polished release: setup takes manual work, and I've only used it on my own Linux machine.

## Why

Most memory systems publish their own numbers, each with a different answer model, judge, prompt or question subset, so the scores can't be compared directly. memory-bench runs them all through one pipeline.

## What it covers

**Systems:** past.dev, Mem0, Zep (open-source Graphiti), Letta (V1 agent, listed as MemGPT), Cognee, Hindsight, MIRIX, EverOS, LightMem, plus a full-context baseline that puts the whole conversation in the prompt.

**Datasets**

| Dataset | Used so far | Full set |
|---|---|---|
| [BEAM](https://github.com/mohammadtavakoli78/BEAM) 100K | 10 conversations, 200 questions | 20 conversations, 400 questions |
| [LoCoMo](https://github.com/snap-research/locomo) | 5 conversations, 999 questions | 10 conversations, 1,986 questions |

Planned next: the full sets, then BEAM 500K and 1M.

## How it works

1. **Ingest** each conversation into the memory system, isolated from all the others.
2. **Recall** evidence for each question.
3. **Answer** in up to two ways:
   - *Unified:* every system only does recall, and the same model answers with the benchmark's prompt. This is the fairer comparison of memory quality.
   - *Native:* the system answers with its own built-in flow, if it has one. This is closer to using the product as is.
4. **Judge** every answer with the same model and prompts.

Models: `gpt-6-luna` for unified answers and for systems that need an LLM to build memory, `gpt-6-sol` as judge, `text-embedding-3-small` for embeddings unless a system ships its own local models. Temperature 0, reasoning off, one judge vote.

## Notes on the setup

- Zep is tested as the open-source Graphiti library with a local Neo4j, not as Zep's cloud service.
- past.dev is a hosted service. Its native answers come from its end-user MCP server and use the model it picks itself.

## Running it

Python 3.11 or newer.

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m memory_bench run \
  --benchmark locomo --data /path/to/locomo10.json --chats conv-30 \
  --method fullctx --method_config '{"max_context_tokens": 120000}' \
  --llm_config roles.json --out runs/example --cache_dir /path/to/cache
.venv/bin/python -m memory_bench report runs/example --out report.html
.venv/bin/python -m memory_bench export runs/example --out csv
```

This calls paid model APIs. `roles.json` sets the model for each role (`reader`, `judge`, `memory`, `summarizer`, `embedding`) and names the environment variable that holds the API key; the key itself never goes in the file:

```json
{
  "reader": {"model": "gpt-6-luna", "temperature": 0, "api_key_env": "OPENAI_API_KEY"},
  "judge": {"model": "gpt-6-sol", "temperature": 0, "api_key_env": "OPENAI_API_KEY"}
}
```

`fullctx` and `bm25` need nothing else. Every other local system runs in its own environment under `~/.local/share/memory-bench` (change it with `MEMORY_BENCH_HOME`); the setup scripts are in `scripts/`, with pinned versions and patches in `third_party/`. Datasets are not included, so get them from their own repositories.

**Layout**

| Path | What it is |
|---|---|
| `memory_bench/methods/` | one adapter per memory system |
| `memory_bench/benchmarks/`, `prompts/`, `scoring/` | loading, prompting and scoring for BEAM, LoCoMo and LongMemEval |
| `memory_bench/_vendor/` | official scoring code and prompts, copied from the benchmarks |
| `scripts/`, `third_party/` | environment setup, lock files, patches |

**Not included yet:** the tests, because they depend on files on my machine, and the internal design notes. Some comments still point to those notes as `docs/...`. Some exported column names are in Chinese.

## Results

First runs on the subsets above are finished. I'm checking them before publishing.

## Funding

Self-funded so far. The past.dev runs used its free sign-up credits. Any sponsored credits will be disclosed here.

## Third-party code and licenses

- `memory_bench/_vendor/` contains code and prompts from BEAM (MIT), LongMemEval (MIT), LoCoMo (CC BY-NC 4.0), EverOS (Apache-2.0) and `rouge` (Apache-2.0). Each file names its source and commit, and the license texts are in `memory_bench/_vendor/licenses/`. **The LoCoMo parts are for non-commercial use only.**
- The Cognee and EverOS adapters are ported from BEAM's runners. The retrieval metrics are adapted from LongMemEval.
- The patches in `third_party/` apply to LightMem (MIT), Letta (Apache-2.0) and MIRIX (Apache-2.0).
- I haven't chosen a license for my own code yet.
