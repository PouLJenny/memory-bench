# memory-bench

A benchmark that compares long-term memory systems for AI agents under the same conditions: same conversations, same questions, same judge, with latency, tokens and cost tracked along the way.

> **Status:** work in progress. The code is not public yet, for two reasons: it bundles some third-party code (such as the official BEAM and LoCoMo scoring scripts) whose licenses I still need to check before redistributing, and the setup is still tied to my own machine, so it needs cleanup before anyone else can run it. I'd like to release it here once that's done. Until then, I'm happy to answer questions about the method in the issues.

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

## Results

First runs on the subsets above are finished. I'm checking them before publishing.

## Funding

Self-funded so far. The past.dev runs used its free sign-up credits. Any sponsored credits will be disclosed here.
