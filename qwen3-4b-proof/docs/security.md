# Soundness and public data

[Single and paired formats](protocol.md)

## False acceptance bound

The [report soundness analysis][analysis] assumes the [Akita extraction guarantee][extract], a fixed validated request, sampled setup and one final submission by a classical oracle prover. Q counts all oracle queries across domains, including abandoned prefixes. For q = (2⁶⁴ − 59)² the proposed bound is

```text
Pr[false report] ≤ min(1, dQ/q + (1 + 2⁻⁴⁰)A + 2⁻⁷⁰²)
```

| Format | Coefficient d | Leading statistical term in bits, log₂(q/d) |
|---|---:|---:|
| Single | 232 | 120.142 |
| Paired, same report | 116 | 121.142 |

These values describe the coefficient of Q in a [time–success analysis][time]. The paired analysis does not multiply two independent failure probabilities. Both branches must support the same false report under a shared query budget.

A collects the remaining extraction and comparison terms, any loss from enforcing a strict running-time limit and the unresolved matching term for the original equations. For example, a 120-bit claim would require showing qA ≤ 23Q for single or qA ≤ 139Q for paired throughout the relevant budget range. Those estimates remain open. See [digest accounting][digests] and the [separate guard construction][guard].

The mathematical analysis does not prove that the binaries implement every equation correctly. The request, leading token candidates, fallback information and column counts are public.

[analysis]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0813-report.md
[extract]: https://opencryptology.org/2026/1983/text
[time]: https://a16zfrontier.com/posts/article/snark-security-and-performance/
[digests]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0814-digests.md
[guard]: https://github.com/ICME-Lab/jolt-atlas/blob/28478d3b81c8af19b068c07778dec8b3fbc46a0a/research/intents/I0820-guards.md
