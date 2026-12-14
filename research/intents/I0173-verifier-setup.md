---
id: I0173
from: [I0001, I0113, I0124, I0143, I0150, I0171, I0172, O0014, O0035, O0036, O0037]
keywords: [Akita, independent verification, setup matrix, public prefix, offloading, peak memory, direct verification, SHAKE256]
---

# How much setup does an independent verifier need at one time?

[O0037](../observations/O0037-setup.md) locates a substantial footprint before the attention range checks. Complete the same verification, including every direct matrix claim. Test whether standalone and grouped openings can consume fewer simultaneous public coefficients.

## Existing construction

The [Akita verifier guide](https://layerzero-labs.github.io/akita/usage/verifier-only.html) distinguishes the whole setup from the [schedule-specific verifier setup](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-pcs/src/scheme/mod.rs#L99-L122). The [offload rules](https://layerzero-labs.github.io/akita/how/setup-offloading.html) still require a trusted registry when earlier prefix commitments participate. The [public field stream](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-types/src/proof/setup.rs#L300-L335) is fixed by the chosen preset seed and field. Its first k entries do not depend on the requested capacity. The [direct verifier capacity](https://github.com/LayerZero-Labs/akita/blob/b2a2506e0f3b4f86321106d253c4a8521c434e99/crates/akita-params/src/layout/setup_envelope.rs#L111-L183) includes the terminal check and all compression maps.

Use only pinned single-row catalogs. Compute each requirement from the approved row and its group layouts, independently of packet metadata. Check the provisioning bounds and registry before using a direct-only construction. Refuse this path if any offload is required. Keep the check policy and the same setup identity. For the comparison, reconstruct the full upstream setup and require equality of the schedule-specific object, including all coefficients, descriptor and registry.

## Lifetime

The arithmetic reductions need the statement and commitments. They never evaluate the Akita setup. In the verifier, delay public matrix expansion until each actual PCS call. Release its references before the next reduction. This is independent of the prover holding several witnesses for one opening. Measure initialized capacity, peak physical footprint and elapsed time in fresh processes on identical public files. Include invalid packets, each point and group order. Never accept an unresolved setup contribution. Count every reusable artifact if preprocessing or caching enters the comparison.
