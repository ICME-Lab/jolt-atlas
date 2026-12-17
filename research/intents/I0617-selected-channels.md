---
id: I0617
from: [I0001, I0078, I0583, I0599, I0613, I0614, F3898, F4159, F4170, F4171, O0306, O0316, O0320, O0322, O0323, E04397, E04398, E04399]
keywords: [QKV, time column, trace transpose, signed high digit, physical range, logical value, sparse fallback, auxiliary norm, H100]
---

# How much can a selected column of carries replace?

The [long vector](../observations/O0323-carry-cover.md) has 570,670 nonzero signed QKV high digits. The 7,089 affected channels lie in 48 of 112 planes. Transmit sorted local channel numbers before the first seal and store their complete time columns on a few new signed planes. Require one mapped slot per selected column, one original column per active slot, no public corrections on selected columns and sorted in-range nonzero corrections elsewhere. Unused slots require no contribution beyond the ordinary range test. A prover need not choose an optimal selection. An uncovered correction must still be accounted for by the original equations.

## Independent bounds first

For [the last read](I0614-final-read.md), verify C+32,768 is a word explicitly. This establishes the input box of F4170 even with only field-valued provenance for the signed trace. Apply the same rule to new high words, while retaining the check that the physical low coordinate plus 32,768 is a word. Both statements use the actual trace coefficients. F3898 takes the projection numerator bound and the weak two-word bound to recover Y. Only then use the [registered bound](../observations/O0306-integer-envelope.md) to derive an absolute high digit at most 32 and invoke F4159 for the projected head interval. Require no small-squared-norm assumption about an arbitrary vector of high words.

## Two linear meanings

Let L be the physical signed low row, P the public multiple and H the selected high word. Set X = L+P, Y = X+65536H. Inference and moment generation use the full Y. The trace reduction uses X and H separately. If g is the original combined coefficient, q the part for L alone and d the new high range coefficient, then

    (g−q)Y + qL + dH = gX − qP + (d + 65536(g−q))H.

For the high terminal, contract g−q along time at the source channel. Weight this contraction by the destination channel basis. Reuse the original gain, head and phase indices at the source. In particular a relocated column does not retain its old channel basis. Include the independent range term on every live high word. Test the same identity on the packed and uncompressed coefficient paths and a regenerated transcript with an inconsistent slot.

## Price

Four and eight packed planes leave the trace width below 512. With C the range widths rise to 948 and 952 respectively. At full length both fit below 960. The signed commitment and active coefficient arrays still grow. The packet must encode the map and all exceptions before any challenges. Compare CPU verification on the same supported packets and measure production-side cost on one H100, including prefix construction, commitment and the changed projection. Partial occupancy is allowed at any length. A smaller map may be more useful if the marginal lists are already short.
