# Join the histogram and occurrence checks in the Q10 device proof

| Field | Value |
|---|---|
| Status | evaluated in run 87 |
| Depends on | [Contracted matrix check](qwen3-matrix-terminal.md) |
| Scope | Standalone CUDA author and independent Rust reader |

## Intent

Compare the existing contracted packet with the delayed rational column (I0641), the signed exterior (I0642) and the committed projection (I0643). O0348 gives the address and byte forecasts. The fixed arithmetic, registration and decision policy define the comparison. This experiment leaves the ONNX workspace and all prior families unchanged.

## Invariants and analysis

Use the last aligned free blocks of the existing mixed forest at padded heights 256, 512 and 1024. Keep the public Gate cover or replace it with the checked single exterior. Bind all early digits, their range checks, the late commitment and the label sum as in the referenced questions. Bind the two probe poles and their mixture before the histogram message. Reduce at the label sum with the rational part carried to the all-ones corner. Send either both endpoints and the signed histogram reads or just those reads. In the former case draw independent column tags after all these fields.

Let A be the reconstructed histogram, G the reduced label claim, θ the corner weight and η the rational multiplier. For tagged endpoints B take α=t and C=(A+t)·B. For projection take α=−A and C=0. With u=θ for θ≠0 and u=1 otherwise, the added sites have weights αᵢ eq(r,j)/u. At θ=0 suppress just the original weights. Verify

    C − G − ηuS = α·L

for the sum S of verified fractional roots and the label column L. This follows by substituting uS=θK+α·R, where K is the original probe sum and R is the projected probe column. Every denominator product must be nonzero. Pad unused sites with key and weight zero. Evaluate the public part of the last key at the fractional point and the label part at r. Use independent tags on issued keys, weights and this equation. Route the private terms into the early trace before its reduction. Do not interpret a label value outside its certified interval.

For the exterior use 34 source and three virtual slices of 16384 unsigned words at word offset 959·1024n. Signed roots use a bias of 32768. Expand e, 1023−e, d and 8191−d exactly. Range coefficients cover the whole padded rectangle here, including positions past live time. The first 25 blocks including gaps are public. Repeated keys have the same labels. Reject excess capacity and unsupported heights without emitting a proof. Select a matching family and policy in advance. The original contracted implementation remains available separately.

## Evaluation

- [x] Check the exact address and sign formulas, including a zero corner and partial last rows. Account for errors separately from claims about native binding.
- [x] Compare five families on the same H100 with identical supplied tokens, fixed policy and warm-up exclusion. Record host checks, device phases, memory, packet lengths, independent vector and paired results.
- [x] Check malformed data, freshly computed inconsistent witnesses, short-height rejection, policy disagreement and both power-of-two transitions. Retain reproducible source and verification commands.

No speed or size threshold is assumed. This experiment excludes any new security level or model quality claim.
