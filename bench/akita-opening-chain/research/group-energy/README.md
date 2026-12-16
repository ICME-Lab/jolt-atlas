# I0500 — signed interval coverage from grouped energies

Use the [same ten inputs](../guarded-norm/README.md), [low energy records](../low-energy/README.md) and [filter coefficients](../short-rectangle/README.md). From this directory with WORK set to the absolute parent of p1001, pnext and the other request directories, run

```sh
mkdir -p "$WORK/group-energy" ../../results/group-energy
clang++ -std=c++17 -O3 -shared -fPIC scan.cpp -o "$WORK/group-energy/scan.dylib"
python3 -Bu scan.py "$WORK" "$WORK/group-energy/scan.dylib"
```

The C++ code checks the two-word group encodings and constructs covers of 1024 channels. The Python code verifies state and energy reconstruction and compares the linear-time contiguous recurrence with an exhaustive endpoint recurrence at the last row of stages 0, 28 and 56 on every input.

In [summary.csv](../../results/group-energy/summary.csv), b indexes the filter trial. Each request uses 57 plane flags. A dyadic node of size at least four costs one stop or split bit. A contiguous singleton costs one bit and a group costs one bit and a ten-bit length minus one. Round only the request total to bytes. Direct entries include plane fallbacks. Coefficient bytes assume four bytes per retained filter output. Filter terms include failed attempts. The optional public moment figure replaces the early b word and both group range reads by a checked value in four bytes. It changes what the verifier learns. See [O0211](../../../../research/observations/O0211-group-energy.md).
