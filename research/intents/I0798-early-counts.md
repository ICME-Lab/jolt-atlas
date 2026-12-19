---
id: I0798
from: [I0778, I0784, I0743, I0793, I0795, I0796, I0797, F5546, F5547, F5886, F5889, F5921, F6189, F6240, F6276, F6281, E05633, E05634, E05635, E05636]
keywords: [independent dictionary, count columns, sparse multiplicities, 25 low bits, complemented product, lossless packing, zero additional bytes, auxiliary ranges, domain separation]
---

# Can the same four early trees certify the dictionary before using it?

This is a prospective alternative to [the separate cubic check](I0784-early-dictionary.md). The deployed Q4Head38 packet has neither the new table meanings nor the challenge order below. A separate protocol domain and new writer and reader would be necessary.

## Use the upper count columns differently

* Keep all 32 public nonnegative counts and the same integer total of 2^31. Keep the count leaves and two product tests for columns 0 through 24. Count an overflow by its number of chunks of 2^25. The mass fixes that number m at no more than 64. Individual upper counts no longer have the interpretation of audited individual bit populations.
* A wide column contains 2^20 cells. Seven such columns at indices 25 through 31 hold exactly the 28 full EXT limbs of 16384 words with 16 bits each. Use four narrow columns at indices 28 through 31 for 16 bit planes of the final limb, reconstructing only the first ten. Use narrow column 26 for up to 64 groups of 25 bits each. Require every auxiliary bit, including unused padding and the spare narrow column 27, to be binary. Use both supplied products on each auxiliary column against the same pole with leaves r-b and r-(1-b). Their product should equal (r(r-1))^A for that alphabet of length A.
* A high chunk represents one typed key by 20 binary digits, one type bit and four complementary bits. For each high digit check that it and its complement sum to the type bit. Thus narrow keys use at most 16 bits and wide keys at most 20. These constraints and the key itself are linear in the supplied bits. Narrow column 25 gives a product of m such linear word factors with a unit tail. Use exponent 2^25. All keys stay within the existing admissible alphabet. Representability must include an entry of frequency 2^31, all distinct high keys and the all-low case.

## Recover the early checks in the right order

Keep the guarded pair of poles and the two word leaf prices early. Hold back the two count leaf prices. After fixing the previous signed charges, use those prices alongside a fresh 14-coordinate point and 33 independent labels for all reconstructions and complement checks. This part is linear in the signed source. It can share the final draw with the row tags under a disjoint allocation of independent outputs. Count truth must follow before an interpretation of any virtual direction word is used.

Only after obtaining that early premise use the existing late rational, head, matrix and normalization reductions. The original reader remains frozen. A zero byte change would still involve a different interpretation of roots, auxiliary layouts, arithmetic and transcript. Prove the proposed claims with explicit costs before drawing performance conclusions.
