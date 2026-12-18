---
id: I0655
from: [I0001, I0406, I0410, I0432, I0543, I0585, I0650, O0139, O0161, O0213, O0297, O0354, O0357, E04669, E04670]
keywords: [Qwen3-4B-Instruct-2507, ARC, order effects, numerical quality, answer policy, generation, paired items, full vocabulary]
---

# When does the 4B integer decoder change an actual answer?

The [common head](../observations/O0354-head.md) has low mean divergence and sometimes changes a high-margin token in fixed text. Check which choices survive when the scored prefix is the end of the user's question. Treat option order as a paired intervention using [the old questions](../observations/O0139-grid-choices.md). Hold the 4B chat template fixed within each comparison. Keep all orders of an item together. Include every question, the ordinary first order, a content-matched mean across rotations, the order stability, total letter mass, unconstrained first choice and ties. Report paired gains and losses and compare the size of order effects with changes of arithmetic. Separate these outcomes from the [long fixed histories](../observations/O0354-head.md).

A single letter is a weak test of reasoning. Also compare independently generated answers to questions with checkable numeric targets. Select by prior panel or by question identifiers, independently of scores. Require the same prompt and output budget and report malformed, truncated and stopped responses. Test causality by independent teacher replay on the actual generated paths. No shortening earns credit for a proof. Hold the complete prompt, response, precision and policy fixed within each proof comparison.

The small checkpoint's prompt concatenation and thinking tags may induce a different task on this checkpoint. Use the [pinned one-user template](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer_config.json) for 4B, preserving its assistant header. Record all IDs or hashes. Separate the floating runtime and checkpoint storage precisions and use complete vocabulary scores with deterministic ties.

## Status

Suspended under E04678 after one of two interleaved batches. [E04679 and the archive](../../bench/akita-opening-chain/research/qwen4b/README.md#suspended-answer-panel) preserve what was completed. No answers were scored.
