# Akita research environment

Follow the [writing rules](AGENTS.md). Keep questions in [intents/](intents/), theorems proved in Lean in [Akita/](Akita/) and observations that motivate ideas in [observations/](observations/). The [root question](intents/I0001-goal.md) branches into Akita, inference, their integration and end-to-end evaluation. Numbered proposals refer to the [original 24 proposals](../bench/akita-opening-chain/akita-ideas.md) and 9 additions. Their numbers are independent of Intent IDs and imply no decision to adopt a method.

## Getting started

Work in this directory. Lean 4.29.1 and Mathlib match the FlashProve versions. This project does not import FlashProve itself. On a Mac with Elan missing from PATH, first run `source "$HOME/.elan/env"`.

```sh
lake build
```

On a new machine install [Elan](https://github.com/leanprover/elan) and run `lake exe cache get` before the first build to fetch the Mathlib build artifacts. Dependencies are pinned in `lake-manifest.json`.

## Working with the files

- Append Events to [the decision log](events.md) using the [Event rules](AGENTS.md#event). Read recent activity with `tail -30 events.md`.

- Edit Intent and Observation Markdown directly. Use English throughout the graph. Search `keywords` and the source text, then follow `from` in both directions. No dedicated command or database is required.
- Write Facts by topic in `Akita/<Topic>.lean` and import the required modules in each file. `lake build` also checks submodules outside the imports of [Akita.lean](Akita.lean). Add modules there to expose them through `import Akita`.
- The build treats warnings as errors. When registering a Fact, also check indirect dependencies manually with `#print axioms`.

To test importing Mathlib and printing axioms without creating a file, run

```sh
printf 'import Mathlib\n#print axioms Nat.add_comm\n' | lake env lean --stdin
```

## Connecting the research to inference

- Read from [fixed weights and low-bit constraints](intents/I0052-reachable.md) through [costs for 28 groups](intents/I0077-mixed-cost.md). Distinguish observed ranges on real data from guarantees for every input.
- Go from [the first layer and repeated IDs](intents/I0080-block.md) to [attention at multiple positions](intents/I0082-positions.md). Sharing by ID may stop working in later layers.
- [Batch verification after generation](intents/I0084-causal.md), [conditions for greedy decoding](intents/I0085-greedy.md), [all layers and the vocabulary table](intents/I0086-joint.md), [low-bit Fold](intents/I0088-word-fold.md) and [costs and limitations](intents/I0089-whole-cost.md) examine the same experiment from different angles.
- Use [the first stop token](intents/I0090-stop.md) and [sequential commitments](intents/I0091-stream.md) as boundary conditions for [integer gate constraints](intents/I0093-product.md), [a reduction that omits auxiliary values](intents/I0094-mlp.md) and [Fold with mixed ranges](intents/I0095-reflection.md).
- The [independent verification procedure and data](../bench/akita-opening-chain/research/qwen-fold/README.md) run outside Lean. Implementation checks do not qualify as Facts.
- From [prior work and open questions](intents/I0104-prior-work.md), explore [table lifetimes](intents/I0096-residency.md), [fixed addresses](intents/I0097-fixed-keys.md) and [costs as lengths grow](intents/I0098-scaling.md). Check existing papers, implementations and their assumptions before choosing candidates. Identify the remaining gap explicitly.
- Combine [embedding-first reduction](intents/I0099-row-first.md) with [row contraction multiply-accumulates](intents/I0100-limbs.md), and [range checks](intents/I0101-range-cost.md) with [four-digit aggregation](intents/I0102-moments.md). Share [partial opening evaluations](intents/I0103-aligned.md) and [the same weight table](intents/I0105-shared-source.md).
- [Per-request verification with shared weights](intents/I0106-pair.md) tested [an existing question](intents/I0017-batch.md) on two responses. Distinguish the conditions for choosing a common point, the information needed for one-sided verification, the number of openings and the bytes delivered.
- Separate [error per fresh draw](intents/I0107-attempts.md) from [conditions for reconciling extracted values later](intents/I0108-affine.md). Security of the full noninteractive implementation remains unproved in both cases.
- [Replacing public Q and K with score gaps](intents/I0109-scores.md) compares the input length crossover, the cost of extra integer checks and the effect of integrating existing rounding.
- [Eliminating the intermediate quotient while preserving both roundings](intents/I0110-rotation.md) follows from divisibility in the Gaussian integers. The opening test on three real digit tables leaves the proof of correspondence with inference open.
- [A two-group opening combining multiple columns at the same point](intents/I0111-columns.md) examines the weight and digit layout. [16-bit accumulation for negacyclic products](intents/I0112-lanes.md) exploits measured weight bounds and shift restrictions. [A three-group opening with individual verification](intents/I0113-bundle.md) processes weights once for two requests.
- [Computing responses with short digits](intents/I0114-packed-response.md) preserves negacyclic signs while accumulating two responses together. All individual and paired openings were cross-checked.
- [Moving binary digits into unused gate space](intents/I0115-paired-limbs.md) fits the checks for all 28 actual layers and the full response in six tables. Examine [costs by stage](intents/I0116-profile.md) and derive [conditions for reducing only numerical terms first](intents/I0117-low-projection.md).
- [An integer grid for the first gate check](intents/I0118-small-grid.md) uses evaluation at infinity and sign constraints to keep intermediates small and reconstruct the original 9 values. Later rounds that retain extension field arithmetic have different costs.
- Limits on [weight checks sharing inputs after fixing rows](intents/I0119-weight-basis.md) motivated examining [costs inside the Akita opening](intents/I0120-opening.md). Separate [conditions for different digit widths in inputs and openings](intents/I0121-opening-basis.md) from [comparisons that change registration](intents/I0122-new-registration.md).
- Use [gate partitioning for one long causal sequence](intents/I0123-panels.md) to study [a proof with a constant number of weight checks](intents/I0124-prefill.md).
- Compare [zero entries in the integer exponential table and exact attention](intents/I0125-exact-attention.md) on the prover and verifier for the same input.
- Test [squaring for digit range checks and sharing gate tables dependent on the first challenge](intents/I0126-square-charts.md) while keeping the 24-round proof.
- Compare [sequential full-vocabulary checks for a long response](intents/I0127-long-reply.md) with a short response at the same total number of processed positions.
- Separate [coefficients shared in four-digit aggregation](intents/I0128-shared-bins.md) from numerical terms that cannot use reflection.
- Compare [building Akita inputs directly from a single causal inference](intents/I0129-trace.md) with reading an existing trace.
- Examine [which errors to count in the last 6 coordinates](intents/I0130-suffix.md) for a long response and the current opening shapes.
- Use the fact that each output becomes the next input to study [when known input rows can combine vocabulary comparisons](intents/I0131-head-cover.md).
- Explore [different coordinate scales for weights and inputs](intents/I0132-head-metric.md) and the effect of reusing prediction positions in both directions.
- Test whether [vocabulary checks without claimed upper bounds](intents/I0133-certified-head.md) preserve the full vocabulary rule and Akita's two-group opening.
- Investigate whether [10 maxima retained during ordinary generation](intents/I0134-decode-max.md) can reduce repeated vocabulary products at proof time without trusting those maxima.
- Use [short digits and matrix splitting](intents/I0135-inner.md) to count the transforms required by Akita's inner commitment.
- Study [how to find both extrema in digit tables](intents/I0136-extrema.md) and why searching signs and low digits requires different amounts of work.
- Check whether [third-round tables built from small fractions](intents/I0137-rational.md) reproduce sumcheck values at the same 9 points.
- Separate model setup from per-request work in [proving one token after 1,024 inputs and proving separate requests with resident weights](intents/I0138-independent.md).
- Examine [errors from reconstructing one omitted point and from intermediate claims](intents/I0139-transcript.md), including claims that adapt as challenges arrive.
- When [connecting the initial and later stages by reusing 10 input coordinates](intents/I0140-entry.md), distinguish independence of evaluation challenges from dependence of acceptance events.
- Study [retaining integers until challenges are known to avoid recomputing attention](intents/I0141-hold.md), charging only for the linear forms needed later.
- Reduce [the same inputs and weights as FlashProve's official integer MoE](intents/I0142-roomy.md) to two Akita groups and compare the entire response including routing.
- Measure [public data transfer and verification cost](intents/I0143-traffic.md) separately for both long inputs and long responses.
- Investigate when [a quotient of the gap from the maximum and virtual remainders](intents/I0144-quotient.md) can remove quadratic work from the verifier.
- Evaluate [a single-head proof that avoids building every score at the verifier](intents/I0145-head-check.md) with real integer inputs and rounding.
- [I0146](intents/I0146-residual.md) verifies residual update differences and normalization from the same short state.
- [I0147](intents/I0147-residual-product.md) combines residuals in one opening using high corrections for 57 stages and separated coefficients.
- [I0148](intents/I0148-existing-qa.md) compares actual equations for FlashProve's shared tables with existing Akita reductions.
- [I0149](intents/I0149-causal-reads.md) pairs causal rows and derives the key and value reads for a shared attention commitment.
- [I0150](intents/I0150-shared-attention.md) connects both model projections to a common attention group and asks whether the winner and both rounding slacks can be evaluated without separate tables.
- [I0151](intents/I0151-root-interval.md) studies recovering the exact normalization multiplier and a 16-bit interval from a single small public label.
- [I0152](intents/I0152-tree-endpoints.md) checks which endpoint sums can be carried across scalar and fraction tree layers.
- [I0153](intents/I0153-shared-words.md) compares the signed source for Akita with the words needed by the attention reduction and retained model projections.
- [I0154](intents/I0154-weighted-rounds.md) uses FlashProve’s equality rounds and the preceding unmasked pair to reduce tree communication.
- [I0155](intents/I0155-embedding-link.md) binds the first residual and the tied vocabulary to a single evaluation with tags for every padded position.
- [I0156](intents/I0156-paired-trees.md) combines residual checks, pairs the last gap and range reads and evaluates the two child fractions of adjacent layers separately.
- [I0157](intents/I0157-channel-defaults.md) tests whether persistent channel values reduce sparse corrections without changing a single integer or proof read.
- [I0158](intents/I0158-key-fold.md) moves the first fraction fold onto projected values and contracts differences of short words in the original rectangle.
- [I0159](intents/I0159-quotient-reads.md) projects linear quotient contributions into two tables and returns to the signed source at the common opening point.
- [I0160](intents/I0160-channel-cut.md) contracts time for separable terms and heads for the rotary term before seven channel bindings.
- [I0161](intents/I0161-state-words.md) tests which residual reads can use the same signed planes as the Akita opening.
- [I0162](intents/I0162-energy-window.md) uses a weighted matrix of products to delay binding both Q/K and residual channel variables.
- [I0163](intents/I0163-prefill-witness.md) checks whether the causal prefill itself can supply the exact shared attention witness.
- [I0164](intents/I0164-product-leaves.md) delays the shift of the 16-bit leaves through two weighted product rounds.
- [I0165](intents/I0165-norm-rows.md) asks whether committed state rows can replace the public query and key normalization labels.
- [I0166](intents/I0166-selected-keys.md) joins three uses of a maximizing key in one hidden-address read and checks causal order.
- [I0167](intents/I0167-multiplicities.md) uses binary multiplicities and a support bitmap to replace public counts in the same four commitment groups.
- [I0168](intents/I0168-channel-slots.md) uses a public directory of channels to bind signed high corrections at an independent point in the state batch.
- [I0169](intents/I0169-packed-forest.md) aligns heterogeneous range calls within the existing histograms and uses both gap endpoints to avoid a separate quotient evaluation.
- [I0170](intents/I0170-reciprocals.md) uses two separately bound representations of the reciprocal to remove the remaining public residual energies.
- [I0171](intents/I0171-one-root.md) tests whether each local point can be kept while sharing one Akita opening and measures retained memory.
- [I0172](intents/I0172-late-residues.md) tests a single late table for all weighted quotients and memberships, with no quotient support or bit panel.
- [I0173](intents/I0173-verifier-setup.md) tests the exact public setup required at each independent verification step.
- [I0174](intents/I0174-terminal-weights.md) evaluates separable and rotary verifier coefficients only at the terminal.
- [I0175](intents/I0175-multiple-roots.md) keeps independent histogram shifts and packs several roots into shared reductions.
- [O0038](observations/O0038-terminal-weights.md) motivates [I0176](intents/I0176-public-pages.md) on verifying direct setup contributions in bounded memory.
- [The digit peak](observations/O0039-digit-peak.md) motivates [I0177](intents/I0177-terminal-digits.md) on terminal coefficient evaluation by binary carries.
- [Opening geometry](observations/O0040-aligned-openings.md) limits reuse of precomputed projections when grouping commitments.
- [Measurements of the tree peak](observations/O0041-tree-peak.md) motivate [I0178](intents/I0178-checkpoint.md) on retaining only higher products.
- [I0179](intents/I0179-comparison-risk.md) bounds the combined ideal collision event of the fixed scalar products and adaptive rational check.
- [I0180](intents/I0180-slack-weights.md) uses both rounding inequalities to test for missing live keys without a table of multiplicities.
- [I0181](intents/I0181-chunked-residues.md) studies one table reduction for weighted chunks and the dependence on context length.
- [O0042](observations/O0042-qa-terminal.md) motivates [I0182](intents/I0182-linear-planes.md) on projecting the linear attention planes at the existing Akita point.
- [I0183](intents/I0183-slack-carries.md) checks wider attention rounding slacks through the existing signed correction table.
- [I0184](intents/I0184-score-bounds.md) tests a layer-specific certificate for all 32-bit score gaps using the registered gains and Q4 rotary coefficients.
- [I0185](intents/I0185-saturated-gaps.md) asks whether the zero exponential tail can absorb the rare extra bit identified in [O0043](observations/O0043-score-bounds.md).
- [O0044](observations/O0044-verifier-peaks.md) measures the interaction between setup pages and terminal digit coefficients.
- [O0045](observations/O0045-combined-opening.md) isolates the bytes saved by combining openings across four matched designs.
- [I0186](intents/I0186-cut-forest.md) tests a shared upper product proof and separately regenerated tiles on the original short words.
- [I0187](intents/I0187-cut-fractions.md) applies the boundary to the seven input fraction sums without interpolating their ratios.
- [I0188](intents/I0188-slot-axes.md) studies the effect of exchanging time and channel bits on the high-word directory. [O0046](observations/O0046-slot-axes.md) measures the remaining occupied slots.
- [I0189](intents/I0189-slot-windows.md) splits each high channel into shorter windows. [O0047](observations/O0047-slot-windows.md) compares commitment widths, range depths and directory traffic.
- [I0190](intents/I0190-quarter-proof.md) prices the shorter high slots in full proofs with separately planned Akita openings.
- [O0048](observations/O0048-opening-peaks.md) compares three cyclic arrangements of the final openings and range trees.
- [O0049](observations/O0049-gate-planes.md) motivates [I0191](intents/I0191-gate-projection.md) on replacing 7,182 MLP evaluations by a projection and a check in the remaining model rounds.

## Recent full-request questions

- [I0192](intents/I0192-stage-product.md) joins the 57 stage products. [I0193](intents/I0193-block-scores.md) shares the score terminals. [O0064](observations/O0064-suffix-overlap.md) examines the effect of terminal overlap.
- [I0202](intents/I0202-shift-work.md), [I0207](intents/I0207-guard-budget.md) and [O0065](observations/O0065-priced-replay.md) distinguish a local work target from the allowance for further oracle queries. [I0210](intents/I0210-split-checks.md) tests smaller comparison groups.
- [I0211](intents/I0211-counter-mixer.md) and [I0212](intents/I0212-short-tags.md) give short tensor tags. [O0068](observations/O0068-round-prices.md) and [O0070](observations/O0070-entry-prices.md) price the previously reserved calls.
- [I0216](intents/I0216-two-points.md) shares the last level of two comparison trees. [O0069](observations/O0069-count-descent.md) measures a count forest on Hopper. [O0071](observations/O0071-two-point-request.md) checks full requests. [I0220](intents/I0220-direct-bins.md) targets the small public tables and [I0221](intents/I0221-paired-memory.md) the largest restored arrays.
- [O0072](observations/O0072-direct-bins.md) compares the direct table, [O0073](observations/O0073-challenge-runs.md) prices contiguous responses and [O0075](observations/O0075-paired-memory.md) checks the streamed producer. [O0074](observations/O0074-roomy-intervals.md) motivates [I0223](intents/I0223-roomy-pair.md) on a shared opening for the matched small MoE.

## Following an idea

The [question about the distribution of attention quotients](intents/I0144-quotient.md) led through [observed gap and rounding ranges](observations/O0001-attention.md) to [checking both in the same 16-bit table](intents/I0145-head-check.md). The Observation records the conditions tested. The [Lean propositions](Akita/Poles.lean) state the assumptions needed for arbitrary inputs.

For example, search the metadata for a known operation and the full text for alternative names. Check the decision log for earlier work.

```sh
rg -i '^keywords: .*RMSNorm' intents observations Akita
rg -i 'sum of squares|row energy' intents observations Akita events.md
```

Read a node's `from` list to find its parents. To see which nodes cite O0001 as a source of ideas, run `rg '^(?:- E[0-9]+ )?from: \[[^]]*\bO0001\b' intents observations Akita events.md`. Only `from` defines these edges. Inspect the Lean proof terms for theorem dependencies.

Parse the ID type and number separately. Run this one-off check from `research/` to detect duplicate or missing IDs, broken references, duplicate parents, cycles, missing or repeated keywords and filename mismatches.

```sh
python3 - <<'PY'
from pathlib import Path
import re
from graphlib import TopologicalSorter

def key(text):
    kind, digits = re.fullmatch(r"([IFOE])([0-9]+)", text).groups()
    n = int(digits)
    width = 5 if kind == "E" else 4
    assert n > 0 and text == f"{kind}{n:0{width}d}", text
    return kind, n

assert key("I0999") < key("I1000") < key("I9999") < key("I10000")
nodes = {}
for kind, pattern in (("I", "intents/*.md"), ("O", "observations/*.md"), ("F", "Akita/*.lean")):
    for file in Path(".").glob(pattern):
        s = file.read_text()
        entries = re.findall(r"^id: (\S+)\nfrom: \[([^\n]*)\]\nkeywords: \[([^\n]+)\]$", s, re.M)
        assert len(entries) == len(re.findall(r"^id:", s, re.M)), file
        if kind == "F":
            assert len(entries) == len(re.findall(r"^theorem ", s, re.M)), file
        else:
            assert len(entries) == 1 and file.name.partition("-")[0] == entries[0][0], file
        for label, line, terms in entries:
            words = [term.strip().casefold() for term in terms.split(",")]
            assert all(words) and len(words) == len(set(words)), label
            k = key(label)
            assert k[0] == kind and k not in nodes, label
            parents = list(map(key, line.split(", "))) if line else []
            assert len(parents) == len(set(parents)), label
            nodes[k] = parents
    nums = sorted(n for k, n in nodes if k == kind)
    assert nums == list(range(1, len(nums) + 1)), kind
    print(kind, len(nums))
from related import _events
for i, event in enumerate(_events(), 1):
    k = key(event.id)
    assert k == ("E", i), event.id
    parents = list(map(key, event.parents))
    assert len(parents) == len(set(parents)), event.id
    nodes[k] = parents
print("E", sum(k == "E" for k, n in nodes))
assert all(p in nodes for ps in nodes.values() for p in ps)
TopologicalSorter(nodes).prepare()
print(len(nodes), "nodes", sum(map(len, nodes.values())), "edges")
PY
```
