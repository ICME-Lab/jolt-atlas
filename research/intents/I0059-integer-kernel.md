---
id: I0059
from: [I0010, I0012, I0052, I0054, I0057, I0058, F0053, F0054, F0056, F0058, F0061]
keywords: [integer kernel, interval decoding, Hermite normal form, LLL, Fold injectivity, QKV]
---

# Can a single Fold recover more digits than the ring dimension?

Even if the column count k of an integer matrix A exceeds 64, its integer kernel need not contain an admissible nonzero difference. Assume we can lift the response uniquely to signed integers. Let B be the interval width for each input component. Take a basis v₁,…,vₙ generating the kernel over the integers. For each i, construct an integer row sᵢ annihilating all earlier basis vectors and having positive inner product dᵢ with vᵢ.

Suppose B ‖sᵢ‖₁ < dᵢ for every i. Express the difference of a colliding pair in this basis and take the last i with nonzero coefficient. The inner product of sᵢ with the difference is then a nonzero multiple of dᵢ, yet its absolute value is less than dᵢ. Thus no collision exists. For unequal widths, use Σⱼ Bⱼ |sᵢⱼ|.

For recovery, start from any integer solution with the same image. Working backward from the last basis vector, compute the lower and upper bounds on the inner product of sᵢ with admissible inputs. Since the width is less than dᵢ, at most one multiple of dᵢ moves the starting inner product into the interval. Find the quotient and update the coefficient of vᵢ. For potentially out-of-range inputs or invalid responses, recheck the range and original image after recovery.

## Required assumptions

We constructed the [experimental matrices](../../bench/akita-opening-chain/results/qwen3-kernel.csv) over the integers. With fmpz_mat in python-flint 0.6.0, we transformed the transpose of A to row Hermite normal form and verified that the transformation matrix had determinant ±1 and the image excluding zero rows was square and nonsingular. We used LLL to shorten only the basis corresponding to zero rows and again checked the equality and determinant. This preserves all integer solutions. We horizontally concatenated the Gram matrix and basis, performed fraction-free elimination, and checked orthogonality, each dᵢ, and the inequality above using integers. We make no assumption on LLL quality. We first tried penalizing the image with a large weight, but even for the first 65 columns a 112-bit weight failed to recover the kernel.

We used the same [8 sets of challenges](I0057-parity.md). The targets were the 9 columns with more than 64 corrections before swapping and the coefficient sums for the [98 distinct IDs of the existing example](I0058-token.md). For the former, we multiplied matrix columns by the registered correction magnitudes. Column names give layer, projection, and input channel, indexed from 0. For comparison, first_keys keeps only the first k columns in ascending ID order for the first trial. bound is the largest uniform integer width passing every row. smallest_vector is the smallest maximum absolute entry among the basis rows obtained. We did not determine the shortest length over the entire kernel. decoded_alphabet is the alphabet size of separately decoded test values, with 0 indicating no recovery attempt.

- For the column with 79 corrections, admissible difference widths were 394–474, distinguishing all 8-bit inputs. For the two columns with 158 corrections, we could not guarantee even binary recovery. The kernel vectors obtained had maximum absolute entries of 5–7, so allowing arbitrary 4-bit values actually causes collisions. The case restricting each position to ±1 remains open.
- For the columns of the 98 distinct IDs, widths were 25–37. With 4 bits we can preserve all 98 values uniquely. The actual first normalization and Q/K/V values do not all fit in 4 bits. This result applies to separate digits or small reads.
- Pivots reached 612 bits. This can support examples of completeness or comparisons of specific layouts, but does not directly accelerate each proof. Compare the costs of constructing the correct map, selecting challenges, verifier membership testing, and extraction.

## Does reducing the row count reduce the information volume?

We proved [interval recovery](../Akita/Interval.lean) in Lean, assuming the elimination conditions for each row, bounds on the admissible interval widths, and an integer basis generating differences with the same image. We checked the numbers in the following [concrete example](../../bench/akita-opening-chain/results/qwen3-kernel-check.log) by external integer computation.

For the first trial, we split 98 rows of Q/K/V into 5 groups of 4 bits from the low end, with only the highest group signed. We recovered each group from 64 response rows by the interval method. All 401,408 integers matched. We hashed the recovered table in ascending ID order using the encoding of I0058. The short inputs total 8,028,160 bits. Even at the measured widths, the responses use 12, 12, 12, 13, 11 bits × 64 × 4,096 for a total of 15,728,640 bits, about 1.96 times as large. Storing this response in place of the original table offered no advantage. Compare answering another read from an already computed response with keeping the short table and using the response only inside check equations.

In the same first trial we also checked collisions directly for the two columns with 158 corrections. For the recorded difference v, at each position we chose the smallest a such that a, a + v were both nonzero integers in [−5,5], and confirmed equality of all 64 responses. Fixing positions alone fails to prevent collisions in this admissible set.
