---
id: O0121
from: [I0085, I0146, I0257, I0302, I0303, I0304, I0305, F0190, F2122, F2129, F2142, F2143, F2145, F2148, F2149, F2150, F2151, O0113, E02447, E02448, E02452, E02455, E02456, E02463]
keywords: [matrix image, padded head, signed Akita catalog, Q10, Maverick, witness length, integer counterexample, vocabulary gap, gain-weighted row]
---

# Tall heads favor smaller image tables, with little change in opening payload

The [protocol question](../intents/I0305-head-images.md) separates an integer image with additional hardness and extraction assumptions from an ordinary commitment derived from known inputs. Use [the two programs](../../bench/akita-opening-chain/research/head-images/README.md) and their archived inputs. The Q10 calculation uses the registered 151936 by 1024 matrix and actual gains. The 202048 by 5120 Maverick comparison uses signed bounds and an archived nonzero count. No device timing was used.

## The gap needs its own certificate

For the [registered Q10 head](../../bench/akita-opening-chain/results/head-images/qwen.csv), the maximum absolute gain is 15680 and the coordinate bound gives |yⱼ|≤505680. Independent coordinate bounds give a maximum row cap of 4668329831. The preliminary energy 2⁶⁰ reduces it to 385362006. The sharp energy of F2148 further reduces the score cap to 231224404. Thus

    gᵢ = 1024 ⌊(a_w+512)/1024⌋ + 511 − 1024 [i<w] − aᵢ

is at most 462449831 for a correct first maximum. This upper bound fits 29 unsigned bits.

Search directions from 95 distinct pairs of weight rows gave [an explicit residual](../../bench/akita-opening-chain/results/head-images/residual.txt). It lies in the signed residual range with squared norm 23529007214708069, root 306783358 and reciprocal 4. All normalized values lie between −23842 and 31237. The [integer replay](../../bench/akita-opening-chain/results/head-images/witness.csv) selected ID 82 at raw 131422745 and rounded 128343. ID 24350 scored −151062606, giving a difference of 282486349. Across the vocabulary 149388 gaps exceeded 27 bits and one exceeded 28. Independent scalar integer decoding and summation matched the ordered score digest.

So exactly 29 bits are needed for one fixed unsigned width for these ordinary gaps on this relaxed final-state domain. The [earlier nine octal digits](../intents/I0085-greedy.md) were explicitly conditional. This witness neither invalidates a previously accepted request nor demonstrates a prompt reaching that residual. No conclusion about other representations follows.

## Conditional widths

Keep the initial [30-bit and 37-bit envelopes](../../bench/akita-opening-chain/results/head-images/heads.csv) for the entire catalog screen. Their relative kernel caps are 1844466859 and 223296356352. For Q10 the refined 29-bit comparison would give 999320743. Use the next q64 table cap and first sufficient rank per D. The common scalar projection of the audit agreed at all 8800 table entries above 255. This does not certify security for the new use.

| Head | Best logical pair (D,ρ) | A in B | T in B | Combined in B | W in i16 bytes |
|---|---|---:|---:|---:|---:|
| Q10 | 512, 3 | 3649536 | 12582912 | 16232448 | 311164928 |
| Maverick | 2048, 1 | 1622016 | 83886080 | 85508096 | 2068971520 |

The [shape scan](../../bench/akita-opening-chain/results/head-images/scaling.csv) compares the same construction under hypothetical residual bounds. At 38 bits, both Q10 body families and the routed down matrix have larger logical image tables than signed W. This is an aspect-ratio effect. It does not assign an actual residual bound to those operations.

## What survives a signed catalog

Use a single polynomial group at one common point for each isolated alternative. Take the minimum of each column across [the layouts](../../bench/akita-opening-chain/results/head-images/plans.csv) independently. Each request for a distinct catalog completed a validated serialization round trip, 170 in all including the second construction. The first witness length is a planner count.

| Head and form | Layouts | Padded i16 bytes | Inner digits | First witness | Estimated payload in B |
|---|---:|---:|---:|---:|---:|
| Q10 W | 11 | 536870912 | 268435456 | 20478336 | 79224 |
| Q10 T and A | 22 | 18874368 | 18874368 | 3673984 | 75883 |
| Maverick W | 13 | 2684354560 | 1342177280 | 42159488 | 79459 |
| Maverick T and A | 50 | 85983232 | 57671680 | 7950208 | 78728 |

The [carry evaluator](../../bench/akita-opening-chain/results/head-images/carry.csv) matched 96 contractions of direct convolutions with specified incoming carry and 12285 shifted dot products at dimensions 1 through 2048 over the base field. These are coefficient checks only.

For the ordinary known-product path [the radix 11 expansion](../../bench/akita-opening-chain/results/head-images/planes.csv) needs eight output planes on the Q10 head instead of eighteen under independent weight magnitudes. Of [the physical layouts](../../bench/akita-opening-chain/results/head-images/derived.csv), only 8 of 48 Q10 and 34 of 92 Maverick layouts selected one 16-bit inner digit. None of the Q10 radix 11 layouts did. For 24 slots, dense separate registration at the most favorable eligible layouts requires 536870912 and 2684354560 B respectively. This is the estimate charging every block every input digit. Empty intersections or a different linear action can lower it.

The first comparison excludes the application reduction and all costs of replacing the original model commitment. The second excludes verifying the extra image table, the product and gap arguments and their composition. Neither number represents total proof bytes, required peak memory, a speedup or a security level.
