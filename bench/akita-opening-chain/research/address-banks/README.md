# Address rounds on the projected terminal

[The design](../../../../research/intents/I0269-address-banks.md) separates the question of how to continue a nonlinear expression from the physical shape of the Akita table. Run [the independent CPU reader](../causal-maverick/README.md#verification) first. Use its CPU, pool, requests and result paths. Choose a fresh temporary directory for TARGET. Execute from this directory.

```sh
set -eu
ulimit -s 65520
export RUST_MIN_STACK=67108864 RAYON_NUM_THREADS=2 PYTHONPATH="$WORK/cpu:$PWD/../early-inputs"
root=../../results/causal-maverick
pub="$root/all/h100"
pin=37891bd32838bb113b00f02de067a51e9159991d2fe6e67b130e15daa3e885c5
pin2=$(cat "$root/embedding-pin.txt")
python3 -B replay.py "$WORK/cpu" "$pub" replay.csv "$pin" "$WORK/local/pool" "$root" "$TARGET" "$pin2" "$REQUESTS"
```

The [driver](replay.py) captures the exact trace equation before each vector is bound, checks it on the original values and constructs two additive restrictions by zeroing the opposite bank. Allocate the constant only once. For layers 0, 1 and 47 the first three rounds evaluate the original recipient's expression on the same eight candidates per group. The last round combines the banks. A variant at layers 1 and 47 binds seven selector values, substitutes them into the gate and charges a fresh random correction on their actual values.

The seed in this diagnostic includes a hash of the original inputs. The replay checks interpolation, arithmetic and each path against a complete archive. It treats all 294 values including the short projections as inputs to an abstract polynomial. It tests neither a replacement transcript for isolated clients nor a new PCS instance. In [the retained CSV](../../results/address-banks/replay.csv) the output hash covers the common vector after the four rounds.
