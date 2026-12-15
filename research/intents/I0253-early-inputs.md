---
id: I0253
from: [I0001, I0230, I0239, I0248, I0252, O0098, E02067, F1583, F1584, F1596, F1640, F1642, F1643]
keywords: [local input projection, late column, checkpoint, relative address, expert-major order, time projection, two-stage sumcheck, Akita]
---

# Can the whole trace-input query be determined while its layer is still live?

The [first connected proof](../observations/O0098-reunite.md) delays the final 52 input evaluations until after all local traces are gone. Keeping the original projections at arbitrary time vectors costs 20.94 GB. It still leaves the local inputs to authenticate. Instead try an additional reduction over the resident matrix in natural order.

## While the layer is present

Retain the first seven row rounds. Use the [row and role reduction](I0248-reunite.md) on one layer at a time to obtain a point (x,y) common to all clients in that layer. If r is a slot's old row, write A for the overlap between eq(r) and eq(x), and Y for eq(y). Ordinary pieces use A Y₀ times their original piece coefficient. The routed gate and up use g Yⱼ, with g equal to A times the old gate and up vector contracted with Y. Both down terms use d Yⱼ, with d obtained from the first five roles of Y.

For each input type, form the time-projected vector. Keep the two rotary projections separate when the weights differ. Use one copy for all gate and up pieces reading the same vector. In a routed type, put the ten low feature bits first, then the seven expert bits, then the high feature block. This makes the relative column weight a product of an expert weight and genuine feature weights. The final model always retains its original expert-major addressing.

Take the row contraction of each resident matrix and sumcheck the local columns. The terminal q fixes a scalar X for each input type. There are four ordinary types per layer, an extra type for rotary layers, two more on routed layers and one final head. This gives 277 X values per client. Each can now enter a local trace argument before releasing the layer. The test will still use them as trusted values.

## After releasing the inputs

Before releasing the matrices compute the other contraction W(i,q) for every output piece and Boolean row i. At each position multiply by the input scalar and the corresponding coefficient, retaining only the ordinary sum and the 16 and 5 routed roles. Keep Y as the new role vector. The two down operands have different scalar inputs. Retain their sum only after weighting. This gives 22 vectors per layer again. The global proof can use [the same reduction](I0252-local-products.md) but now ends at model inputs built entirely from the X values and public weights.

For the verifier, overlap the low ten features of q with those of the final column point once per layer. Sum the remaining weights over the physical slabs of each input, applying the inverse of the relative order. Compare these 52 results with the independent direct contractions. Do not accept a late projection supplied by the prover.

Price the extra matrix scans, independent verification, communication and retained storage. Compare the new peak with the 79.28 GB allocated in O0098. Check whether this schedule can make room for immediate local commitments. Do not infer that disclosing the X values authenticates them or that precommitted local states can be omitted.
