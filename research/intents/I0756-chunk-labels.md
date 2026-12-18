---
id: I0756
from: [I0370, I0371, I0753, I0754, I0755, F0920, F1140, F2556, F2562, F5600, F5607, F5611, F5613, O0395, E05349, E05350]
keywords: [sparse query, multiplicity, aligned chunk, low-coordinate sum, implicit repetition, query selector, private increment]
---

# How many query addresses does a label scatter need?

An active key normally needs two addresses in the pooled rectangle. Within one query, a large number of keys may have exactly the same current and predecessor mass. Turn a multiplicity m into one chunk for each set bit of m. Order chunks by descending length. Keep one explicit key per record and repeat the query address and both labels over the chunk. The alignment argument of [I0371](I0371-aligned-runs.md) needs only public counts at each length. The exact list size and the number of chunks can differ from powers of two.

At a multilinear terminal point, the low coordinates of a chunk sum to one. The expanded read of the query can therefore be routed to one query address per chunk. This also contracts the comparison of tile numbers from I0755. For a product against a key-dependent quantity, perform the sumcheck over the true expanded list first. The key still has one address per record. Never multiply two independent sums to recover a pointwise product.

In logical 16-bit words, two addresses cost 2m for m records. With c chunks, one key and a repeated triple cost m+3c, before auxiliary tables, padding or proof overhead. Compare to the two-address layout with private label runs. Try a further contraction for tables where the increment from current to predecessor is small. Order the chunks of each width by decreasing increment. Three nested private cuts for the registered 4096-unit profile could leave just a query address and current label per chunk. These cuts are independent of the true count histogram. They must define one and the same coefficient vector in every check.

The final rows have unusually low density. Re-evaluate across all positions, including the short early queries, before inferring a memory or speed advantage.
