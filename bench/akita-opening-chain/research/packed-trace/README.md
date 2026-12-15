# Packing the trace before the layer is released

[I0254](../../../../research/intents/I0254-packed-trace.md) needs a group of short signed polynomials evaluated at a common time, feature and high address. Use the same [planner instrumentation](../layer-groups/plan.inc) as the model test. Hold the opening basis at three, replan the inner basis, and require a round trip through the validated schedule catalog. Use the unmodified Akita checkout described in the [single-root experiment](../single-root/README.md).

## Inventory

Each plane spans 1,024 features at 1,024 times. Each cell is split into enough signed coefficients of the stated width for the interval. For an unsigned low residue subtract half the radix and add it back during affine reconstruction. The most significant chunk uses an arithmetic right shift. In the gate, add 128 before encoding so that the high 15 bits and a signed low byte fit into 23 bits. [The policy](https://github.com/anthropics/FlashProve/blob/9e2bdd8ff5bf9c62f18263d7dac189b0400b260c/docs/model.md#9-range-conditions) bounds each residual before and after an update by an absolute value below 2³⁹. Use 41 signed bits for the increment. The counts cover only the projections in the live trace experiment.

| Quantity | Planes before splitting | Signed bits |
|---|---:|---:|
| Aligned Q and K | 6 | 27 |
| Wide V | 1 | 16 |
| Two stream increments | 10 | 41 |
| Wide gate with offset | 16 | 23 |
| Up | 16 | 16 |
| Three ordinary inputs | 15 | 12 |
| SiLU | 16 | 13 |
| Router, odd layers | 1 | 19 |
| Selected input, odd layers | 5 | 12 |

Add seven reads on a routed layer for the route bits in spare rows of one physical plane. Preserve those rows outside the router mask. For k extra address bits a polynomial has 2²⁰⁺ᵏ entries. Round the number of polynomials up after pooling all the logical planes. With a single client check k from zero through seven. With 24 check zero through ten.

## Reproduce

Set AKITA to the pinned checkout and WORK to a fresh scratch directory. Invoke from here with Rust 1.99.1 and Python.

```sh
bash run.sh "$AKITA" "$WORK"
python3 -B audit.py ../../results/packed-trace
```

[The table](../../results/packed-trace/catalog.csv) records counts of inner digits, partials, packed coefficients, image coefficients, response entries, first and recursive witness entries, setup elements and commitment, estimated proof and catalog bytes. The geometry field lists width, ring dimension, subring dimension, positions per block, live blocks, inner digits, log basis, inner rows and the two counts of challenge terms. source_B budgets two bytes per physical entry even if an eight-bit source could be stored in one. partial_B assumes two field limbs of eight bytes each. image_B uses eight bytes per coefficient and response_B four. These are distinct buffers with different lifetimes. The three fields ending in 24 compare the total work for 24 recipients with the same commitment geometry.

The recipient_B estimate adds the commitment, planner proof payload and local_B. The latter counts the terminal trace queries, final PCS values, binding the queries and the 10+k packed rounds with two elements per round. The joint case charges the longer 160-byte paths. This omits the preceding feature and time passes, session framing and the initial path binding their inputs. The implementation uses a common padded layout for both layer types. Only the [live run](../live-trace/README.md) measures time or actual proof sizes.
