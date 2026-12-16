# Exact causal forests at observed lengths

Run from this folder with Python 3.12 and the [original](../unit-reasoning/README.md) and [masked](../sink-quality/README.md) generated-length records.

```sh
python3 -B cost.py ../../results/exact-strips ../../results/unit-reasoning ../../results/sink-quality
```

The [counter](cost.py) implements [I0438](../../../../research/intents/I0438-exact-strips.md). It validates every low-axis alignment and tree cut, checks each area and side budget and tests candidate rounding against all larger multiple-of-four capacities through the next cap on small inputs. The exact mask uses 128 of 224 physical groups for sink128. A public block of b bits costs 16(b²+4b+2) bytes in the paired reduction. The calculation excludes commitment, linear check, opening, public tensors, side information and framing. See [O0164](../../../../research/observations/O0164-exact-strips.md).
