"""Integer bounds and local witnesses for signed 24-bit Q10 projections.

Run on the public model files only. No prompt, trace or weight matrices.
"""

import csv
import hashlib
import math
from pathlib import Path
import struct
import sys

BASE = (1 << 24) ** 2
LIM = 1 << 32


def ceildiv(a, b):
    return -(-a // b)


def operator(a, b, c, d):
    # An exact proposed integer norm. Always verify both principal
    # minors and the determinant. Diagonal sign flips do not matter.
    u, w, v = a*a+c*c, a*b+c*d, b*b+d*d
    r = math.isqrt((u-v)**2+4*w*w)
    z = math.isqrt((u+v+r)//2)

    def valid(k):
        i, j = k*k-u, k*k-v
        return min(i, j) >= 0 and i*j >= w*w

    z += int(not valid(z))
    assert valid(z) and (not z or not valid(z-1))
    return z


def diagonal(norm, a, b, c, d, angles):
    if norm <= 4_000_000_000:
        return (norm,)*4
    # For a dominant pair charge large weights only to the two
    # coordinates with the largest gains, one per side. Check
    # diag(k) - M^t diag(q)^(-1) M after clearing both denominators.
    top = ceildiv(norm, 10**7)*10**7 + 10**7

    def proposal(small):
        q = (top,small) if abs(a) >= abs(b) else (small,top)
        k = (top,small) if abs(c) >= abs(d) else (small,top)
        return (*q,*k)

    def valid(small):
        u,v,k,l = proposal(small)
        for x,y in angles:
            f,g,h,j = a*c*x, -a*d*y, b*c*y, b*d*x
            p = u*v*k - v*f*f - u*h*h
            q = u*v*l - v*g*g - u*j*j
            r = v*f*g + u*h*j
            if min(p,q) < 0 or p*q < r*r:
                return False
        return True

    low, high = 0, top
    while high-low > 1:
        mid = (low+high)//2
        if valid(mid):
            high = mid
        else:
            low = mid
    assert valid(high)
    return proposal(high)


def energy(s):
    if s == 17:  # class s >= 17
        return 136*BASE
    h = min(1 << 29, (1 << 31)//(2*s-1))
    total = min((h*h+2*h-4294)//32, 1 << 53)
    return s*s*total


def bound(values, s):
    e = energy(s)
    assert e <= 200*BASE
    if s == 17:
        return max(values)*e, max(values)
    pairs = (1 << (47 if len(values)==64 else 46))*s*s
    return min((u*e+pairs*sum(max(0, v-u) for v in values), u)
               for u in [0]+values)


def rotation(g, a, j, trig):
    h = math.isqrt(32*a*a+4295)
    s = ((1 << 31)+h)//(2*h)
    y = (g[j]*a*s+(1 << 23)) >> 24
    c, u = trig
    if j >= 64:
        c, u = -u, c
    v = ((y*c+8)//16, (y*u+8)//16)
    assert -32768 <= a < 32768 and max(map(abs, (y, *v))) < (127 << 16)
    return v


def example(qg, kg, pairs):
    # Use two different causal keys in the same Q4 phase class.
    # Other rows of K are zero. A difference of two scores is a
    # lower bound on one gap, without knowing a maximizing position.
    best = (0,)
    for h, at in enumerate(pairs):
        for qc, rows in at.items():
            i = rows[-1]
            for kc, keys in at.items():
                if len(keys) < 2 or keys[1] > i:
                    continue
                d = qc[0]*kc[0]+qc[1]*kc[1]
                w = qc[0]*kc[1]-qc[1]*kc[0]
                for q in (h, h+64):
                    for k in (h, h+64):
                        if abs(qg[q]*kg[k]*(d if q == k else w)) < LIM*9//10:
                            continue
                        for amp in (16, 32, 64, 128, 256, 1024):
                            a = rotation(qg, amp, q, qc)
                            x = rotation(kg, amp, k, kc)
                            y = rotation(kg, -amp, k, kc)
                            left = sum(p*r for p, r in zip(a, x))
                            right = sum(p*r for p, r in zip(a, y))
                            if abs(left-right) >= LIM and (best == (0,) or (amp,-abs(left-right)) < (best[6],-best[0])):
                                best = (abs(left-right), i, keys[0], keys[1], q, k, amp,
                                        qg[q], kg[k], *qc, *kc, *a, *x, *y, left, right)
    return best


def run(root, out):
    counts = []
    start = 28*9216+4096
    with ((out/"bounds.csv").open("x") as f, (out/"pairs.csv").open("x") as p,
          (out/"scales.csv").open("x") as s, (out/"witness.csv").open("x") as w):
        main, parts, scales, examples = [csv.writer(dst, lineterminator="\n") for dst in (f, p, s, w)]
        main.writerow("T layer max_gain_q max_gain_k max_pair_norm energy_only_gap paired_gap diagonal_gap rounding total bits fits model_sha256".split())
        parts.writerow(["T","layer"]+[f"p{j}" for j in range(64)]+[f"{s}{j}" for s in ("q","k") for j in range(128)])
        scales.writerow("T layer scale_min scale_max energy_numerator pair_threshold pair_cost q_threshold q_cost k_threshold k_cost".split())
        examples.writerow(("T layer gap query key_plus key_minus q_lane k_lane amplitude gain_q gain_k "
                           "cos_q sin_q cos_k sin_k q0 q1 kp0 kp1 km0 km1 score_plus score_minus").split())
        for t, case in [(64,"p54"), (256,"p216"), (1024,"p1001")]:
            raw = (root/case/"public/model").read_bytes()
            assert len(raw) == start + t*128 + 4096 + 513*2
            digest = hashlib.sha256(raw).hexdigest()
            co, si = (struct.unpack_from(f"<{64*t}b",raw,start+k*64*t) for k in (0,1))
            phases, terms = [], []
            for j in range(64):
                at = {}
                for i, (c, u) in enumerate(zip(co[j::64], si[j::64])):
                    assert c*c+u*u <= 17**2 and max(abs(c),abs(u)) <= 16
                    at.setdefault((c,u), []).append(i)
                phases.append(at)
                terms.append({(abs(c*d+u*v),abs(c*v-u*d)) for c,u in at for d,v in at})
            ok = fails = 0
            for layer in range(28):
                g = struct.unpack_from("<256i",raw,9216*layer+4096)
                qg, kg = g[:128],g[128:]
                q, k = max(map(abs,qg)),max(map(abs,kg))
                values = []
                left, right = [0]*128, [0]*128
                for j, terms_j in enumerate(terms):
                    a,b,c,d = g[j::64]
                    values.append(max(operator(a*c*x,-a*d*y,b*c*y,b*d*x) for x,y in terms_j))
                    left[j], left[j+64], right[j], right[j+64] = diagonal(values[-1],a,b,c,d,terms_j)
                parts.writerow([t,layer]+values+left+right)
                greatest = first = second = 0
                for scale in range(2,18):
                    val, u = bound(values,scale)
                    qa,qu = bound(left,scale)
                    ka,ku = bound(right,scale)
                    scales.writerow([t,layer,scale,scale if scale < 17 else 16519105,energy(scale),u,val,qu,qa,ku,ka])
                    greatest = max(greatest,val)
                    first = max(first,qa)
                    second = max(second,ka)
                simple = ceildiv(2*max(values)*max(map(energy,range(2,18))),256*BASE)
                ideal = ceildiv(2*greatest, 256*BASE)
                error = 2*17*(16*(q+k)+17)
                selected = ceildiv(first+second,256*BASE)
                total = min(ideal,selected) + error
                assert ideal <= simple
                main.writerow([t,layer,q,k,max(values),simple,ideal,selected,error,total,total.bit_length(),int(total < LIM),digest])
                if total < LIM:
                    ok += 1
                else:
                    sample = example(qg,kg,phases)
                    assert sample[0] <= total
                    if sample[0] >= LIM:
                        fails += 1
                        examples.writerow([t,layer,*sample])
            counts.append((t,ok,fails,28-ok-fails))
    print("height, certified, local counterexample, open",counts)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
