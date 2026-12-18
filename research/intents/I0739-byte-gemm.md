---
id: I0739
from: [I0001, E00211, E00418, I0652, O0357, O0388, F5514, F5518, E05278]
keywords: [Qwen3-4B-Instruct-2507, exact projection, CUDA, integer GEMM, signed bytes, sparse edits, QKV, SwiGLU]
---

# Which products can use the registered word as two GPU operand planes?

The last binary64 product guard is effective for Down. For QKV, Gate and Up the result fits int32, but the input norm permits a few coordinates outside the signed 16-bit interval. The model registration stores 54 changes to Up. Both sources already have sparse edit lists. Reuse these lists in the actual product, preserving the exact input direction and the complete output scores.

Write a=w+u and b=x+v with signed words w and x. Keep both corrections by adding wv and ub to the signed product. Form w=l+256h+128 with l,h in the signed byte range, and similarly x. Each of the four byte products has absolute partial sums bounded by 2560·128². Their combination can use the sums of the signed input words and an integer constant to undo centering. Concatenate the two rows and columns, evaluate the resulting four blocks in one product and consume the result directly. Compare the initial expansion with offline packing, and account for all auxiliary memory.

Check the signed endpoints, edits colliding at the same position, accumulator conditions and every output in the test requests. Compare whole device times with the same registration, layout, reader and packet. Consider extending the scheme to wide projections only with evidence that the extra byte planes and corrections remain worthwhile.
