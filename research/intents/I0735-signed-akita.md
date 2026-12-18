---
id: I0735
from: [I0001, O0386, I0112, I0114, I0231, I0233, E05262, E05263, E05264]
keywords: [CUDA, signed root, Akita, negacyclic convolution, response, coefficient packing, CRT, low bit, H100]
---

# Which parts of CUDA Akita still need general field arithmetic?

An LLM proves openings of three signed tables, each with a contiguous physical prefix and virtual zeros. Use the root input type to specialize the arithmetic. Leave the challenge bytes, rejection predicate, recursive witness, registration, public wire and independent reader fixed. Measure time inside a request after registration. Separate the preparation of reusable weights from the cost of fresh tables.

## A two-residue inner commitment

For an A row with at most 1024 columns and degree 2048, each of the three centered 22-bit digits of a matrix coefficient has a signed convolution of magnitude at most 2^57 with any int16 trace. Test the existing split matrix path under this bound. The 4096-column model has a different bound and stays on its offline path.

## Packing and response

A dot product lane spans at most 4096 coefficients. Center the two halves of each field weight individually. Accumulate four signed products per extension weight and one shared sum of source values. Undo the two biases only at the end. Check both independent components, including the high bit and a negative input at the endpoint.

Each response coefficient is a sum over a sparse signed challenge with at most 512 times 41 terms. Evaluate on a doubled ring with a negated first half. Use 32-bit entries there so that negating −32768 works. Check term offsets, positions and magnitudes before using the narrow accumulator. Test a direct shared-memory version first. If bandwidth or challenge arithmetic dominates, the retained low coordinate of F0382 also permits a matrix product over subring indices. Explore an offline layout for the model only if the saving justifies the memory.
