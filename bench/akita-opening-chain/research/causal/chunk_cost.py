"""Sizes for a hypothetical partition of the Q10 folded rectangles.
Exclude all other protocol parts. No catalog is predicted here.
"""
import csv
from pathlib import Path
import sys
from math import log2

p = 2**64-59
q = p*p
cap = q//(2**100)
base = 224*1024**2
assert cap == 268435455
with Path(sys.argv[1]).open("x") as f:
    w = csv.writer(f,lineterminator="\n")
    w.writerow("height total_occurrences max_width live_cost min_chunks padded_chunks axis_bits per_chunk_occurrences pole_cap conditional_units conditional_bits one_table_units signed_source_B table_terminal_B separate_terminals_B minimum_scalar_histograms upper_both_slacks_Bits".split())
    for a in range(5):
        t = 1024*2**a
        n = 224*t*t
        assert n == base*4**a
        m = 20
        each = cap - 65536 - (m + 8)
        minimum = 1
        while True:
            k = (minimum-1).bit_length()
            if (n+minimum-1)//minimum <= each-k:
                break
            minimum += 1
        k = (minimum-1).bit_length()
        chunks = 2**k
        assert chunks==4**a and k==2*a
        size = n//chunks
        assert size*2**m < p and size==base
        poles = size+65536
        units = m+8+poles+k
        assert units<=cap
        if k:
            assert 2*size + 65536 + m+8+k-1>cap
        scalar = (28*200*128 + 12*1024)*t + n
        w.writerow([t,n,m,m+8,minimum,chunks,k,size,poles,units,'%.8f'%log2(q/units),m+8+n+65536,
                    8*2*65536*chunks,16*(8+2*k),16*8*chunks,
                    (scalar+cap-1)//cap,(2*127*t-1).bit_length()])
