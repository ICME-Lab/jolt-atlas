# Proving a common-mass projection

Build with the same [Akita checkout and tools](../sink-proof/README.md). The [planner](../common-layout/README.md) produces PLANS/25-1/pair.akita. The one-group [attention plan](../sink-proof/build.sh) produces SINGLE/late.akita. FIXTURES is WORK from the [common-mass panel](../common-quality/README.md). Use a new absolute BUILD. All variable paths are absolute. From this directory with CARGO_TARGET_DIR and AKITA_QA unset run

```sh
here=$PWD
bash build.sh "$AKITA" "$BUILD"
cd "$BUILD"
cp "$PLANS/25-1/pair.akita" "$SINGLE/late.akita" .
export RAYON_NUM_THREADS=4 RUST_MIN_STACK=67108864
out="$here/../../results/common-proof"
python3 -Bu "$here/trials.py" "$BUILD/target/release/common-proof" "$FIXTURES" "$out"
python3 -B "$here/serial.py" "$out"
```

[Construction](../../../../research/intents/I0436-virtual-mass.md) and [range conditions](../../../../research/intents/I0435-common-mass.md) apply at R=2²⁰ and K=1. [main.rs](main.rs) binds public mask, signed inputs, output matrix, projected outputs and exponential table. It checks a channel envelope over all visible prefixes, checks table order and endpoints and reconstructs every projected coordinate on the producer. The tighter predecessor inequality uses [the prior enumeration](../common-layout/README.md) for the pinned bytes. [ranges.rs](ranges.rs) checks the active remainders and the adjacent masses under the stated accuracy rule. Disclose sends each pair of 16-bit remainder words, each pair of threshold slacks and each signed 32-bit shift. Compact supplies the 65536 public counts for all range words including padding. It commits the high remainder word and two components per shift in a padded 25-variable signed polynomial. The product reduction exposes the evaluation needed for the low remainder and threshold slacks on the virtual table.

Both treatments bind cross terms, then commit one 20-variable signed polynomial for the frequency vector. [opening.rs](opening.rs) uses the paired tree from [the public experiment](../sink-proof/README.md), the registered predecessor and exponential columns and a fresh linear reduction to both point claims in the compact case. The early and late commitments share a native opening. The compact verifier reads no private occurrence vector, projected numerator, shift vector or word array. The public stage, counts, commitments and reductions still disclose information.

[Trials](trials.py) pins both catalogs and [all fixture files](../../results/common-quality/fixtures.csv). Order the four treatments by full then short, disclose before compact. Start with indices 0,1,3,2 and add the round index modulo four. Retain complete producer and verifier pairs for recovery only under unchanged inputs and hardware. Test corruptions of copies of both last full responses. The producer's warm interval begins after setup and checking the public inputs. Prepare includes witness generation, output checks, serialization of advice and conversion of the early source. Project includes the range reduction in the compact variant. Histogram includes combining the directions. The opening interval includes hashing advice into the outer binding. Ranges counts bytes already in reductions. Bound adds public reading and checking to warm. The verifier warm interval starts after reading the files. After_prepare is the remainder of warm production after the prepared data are available. Times are seconds. RSS counts peak resident bytes for a process.

[Serial calculation](serial.py) considers a single payload transmission at fixed throughput between warm producer and warm verifier. For bytes saved S and extra combined compute time d, compact saves S/r−d seconds at r bytes per second. Report the indifference rate only when d>0. The two sample rates are in decimal MB/s. The calculation excludes setup, I/O, simultaneous execution, transport overhead and the identical public arrays. It does not measure network performance.
