# I0517 — complete hidden normalization

Use the local Q10 [trace layout](../reverse-scale/README.md) at TRACE, the integer library from [bounded-scale](../bounded-scale/README.md), and Python 3.12 with NumPy. WORK is the common scratch parent. The geometry uses the ten historic inputs from short-rectangle. Reference uses four of those inputs and the rank_switch counters from bounded-scale.

```sh
set -e
d="$WORK/centered-normalization"
mkdir -p "$d" ../../results/centered-normalization
python3 -Bu geometry.py "$TRACE"
python3 -Bu reference.py "$TRACE" "$WORK/bounded-scale/norm.dylib" "$d/data" p54 p216 p1001 wiki23
```

[Geometry](geometry.py) accumulates the exact row energy using the old rule. V is the sum of all X² and Y² in a physical lane. The last logarithm uses an honest independent sign experiment and a union bound over the 128 answers in each lane. Support bytes count transcript challenges. The response includes four bytes per signed answer and one packed parity bit per lane. [Reference](reference.py) derives the old rule from integer roots and the adaptive rule via the separate C++ kernel. It packs signed low arrays, the old auxiliary, and every occupied high time vector with the public bitmap. Inputs, outputs, gains, directory and the whole packed reference are hashed independently. The chronological hashes use little-endian i32. The packed reference uses little-endian i16.
