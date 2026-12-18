# Writing Intents, Facts, Observations and Events

Record a research question as an Intent, a proved proposition as a Fact and a result observed under specific conditions as an Observation. Record research activity as Events. Keep the original nodes and their relationships in Git. Search and aggregate them as needed. The IDs below illustrate the format and reserve no numbers.

Implementation is part of research. A constraint encountered in code can reveal a mathematical property or a new condition under which an earlier result holds. Record these discoveries in the graph so later work can build on them. For reusable mathematical claims, make the assumptions explicit and prove them in Lean as Facts. Record findings specific to a model, device or experiment as Observations with their conditions.

## Choosing a direction

Actively investigate existing discoveries, inventions and methods to avoid reinventing the wheel. Search the graph by keyword and text, follow relevant `from` links in both directions and check the [decision log](events.md) for earlier work, including work predating the graph. Check which assumptions carry over. An existing result may still need a Lean proof or a test in this setting.

New insights can make an old problem tractable or reveal a direction that was hard to imagine earlier.

Include [Recommendations](recommendations.md) in ordinary text searches. The user and their curation assistant append one source per line with consecutive IDs starting at R00001. Researchers leave this file unchanged. At a natural pause, browsing the latest entries may turn up an unexpected connection. These reading suggestions sit outside the graph, so cite the original source if it informs the work.

When a line of research is put on hold, an Event describing the open question, what stood in the way and what would make it worth revisiting can help a future researcher recognize when that obstacle has lifted.

An Event can preserve a promising idea while work on the current question continues. If a new insight makes an old problem worth revisiting, linking the earlier Event and the new insight in `from` helps explain what changed.

When progress stalls, looking across the whole research graph can bring other possibilities into view. Pursuing the first promising idea can make others easy to miss. Brief notes in Events can be enough to compare the possibilities after the review and choose which to pursue.

As a research question takes shape, an Intent can bring together the question, why it matters, what related Facts and Observations establish and what remains open.

When new evidence emerges, it helps to know whether a direction still looks promising or why it was put on hold or abandoned. Events can trace how the evidence shaped each decision, while the Intent can summarize the current assessment and the reasons behind it.

## Language and metadata

- Write titles, descriptions and other research prose in English. Preserve technical identifiers, equations, source links and literal data.
- For Intents, Facts and Observations, use only `id`, `from` and `keywords` in that order. Give each of these nodes a nonempty, single-line list of English search terms separated by a comma and a space. Keep commas and brackets out of individual terms. Choose specific operations, methods, mathematical properties or alternative names a researcher would search for. Reuse established spellings where applicable. Keywords have no effect on graph edges.
- Assign consecutive IDs separately from `I0001`, `F0001` and `O0001`. Keep IDs when renaming files or theorems. Never reuse an ID.
- Pad each positive decimal number to at least four digits in filenames, text, links and check output. After 9,999, expand the number as in `I10000`. Parse the type and the entire digit string, then compare, sort and allocate IDs by integer value. Avoid fixed-width slicing and lexicographic filename order.
- In `from` list the existing IDs that inspired this node. Any of the four types can be a parent. Use `[]`, `[I0001]` or, for example, `[I0001, F0002, O0001]`. Avoid duplicates, self-references and cycles. Derive children by searching `from`.
- When a measurement inspires a new question, link the Observation to the original Intent and the new Intent to that Observation. Inspect Lean proof terms for actual lemma dependencies. Keep empirical conditions distinct from proved properties.

## Event

Maintain the [technical decision log](events.md) as a single append-only file. Record technical choices, reasons, sources, measurements and open issues as they become known. Choose the granularity appropriate to the work. Save each entry immediately, without waiting for a report or the end of the task. Commit the additions.

Write one English bullet per line, without headings, dates or keywords. For example:

```markdown
- E00001 from: [I0001, O0001] The measurement motivates testing a smaller table.
```

Use the next consecutive Event ID, padded to at least five digits. List only direct sources in `from`. Use `[]` when none are known. File order records chronology, so link an earlier Event only when it informed the work. E00001 through E01875 were numbered retrospectively and their empty lists indicate unknown provenance. Preserve all earlier entries and append corrections or changes of direction as new Events. When correcting a statement, include the original node’s ID in `from` and quote the relevant passage verbatim in double quotes on the same line so searches for the original wording also find the correction.

## Intent

Use one Markdown file per question, such as `intents/I0001-short-name.md`. Start with YAML front matter. The body is free-form and may include hypotheses, possible counterexamples and explanations of dead ends.

```markdown
---
id: I0001
from: []
keywords: [LLM inference, proof generation, Akita]
---

# Research question

Explain the idea and its motivation.
```

## Fact

Place the metadata and description in a documentation comment immediately before the theorem in a Lean file under `Akita/`. Include the assumptions in the proposition.

```lean
/--
id: F0001
from: [I0001]
keywords: [linear recovery, summary kernel, vanishing read]

Describe the theorem here.
-/
```

Before registering a Fact, check `lake build` and `#print axioms Fully.Qualified.TheoremName`. Exclude direct or indirect dependence on `sorry`, `admit` or custom unproved axioms. Keep conjectures in Intents.

## Observation

Record an observation that could inform another idea, together with the conditions under which it was made. Use one Markdown file per observation, such as `observations/O0001-short-name.md`, with the same YAML front matter as an Intent. Identify the subject, conditions, result and limits. Link measurements and sources where available. Separate the observed scope from interpretations or predictions under different conditions. Individual experiments need no exhaustive catalog.

```markdown
---
id: O0001
from: [I0001]
keywords: [causal attention, score gap, rounding remainder]
---

# Observed result

Describe the subject, conditions, result and scope. Link the data or sources.
```
