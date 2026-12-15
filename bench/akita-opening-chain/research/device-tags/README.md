# Short challenge draws and count products on Hopper

[I0213](../../../../research/intents/I0213-device-tags.md) compares the five changed draw shapes and the early and late comparisons. [I0214](../../../../research/intents/I0214-count-levels.md) compares four upward passes through the count trees. Both use [I0203's cyclic warp code](../cuda-duplex/README.md) and public synthetic inputs only. All local prices refer to one challenge and a specified conditional loss.

## Reproduce the comparison

Use the pinned checkout, plain manifest and clang++ from [the duplex experiment](../cuda-duplex/README.md). In this directory set `plain` to the directory with the standalone Cargo manifest and lockfile. Set `CXX` to a clang++ supporting SM90 and NVPTX. The recorded build used Homebrew LLVM 19.

```sh
out=$(mktemp -d)
sh build.sh "$out" "$plain"
```

On a Hopper host extract `bundle.tar` into a fresh directory. Run `python3 -B driver.py trial` there. Copy the four files under `trial` back to `$out/trial`. On the original host run

```sh
python3 -B summary.py "$out/trial" "$out/results" "$out/reader"
```

[Raw samples](../../results/device-tags/samples.csv) use 128-thread blocks, one stream and preuploaded graphs. Each device interval excludes setup and the initial upload. The sync interval includes the launch and synchronization. The return interval also includes the status and challenges or the roots. The optional read of expanded coefficients is outside these intervals. Timings across jobs are separate observations. Each aggregate sums jobs by sample before reporting quantiles. Reusing a job in several rows does not increase the sample size.

## Challenge checks

[Cases](cases.py) specify 27 jobs. The initial comparison draws six elements. The late comparison draws all slopes as one pool followed by a separate pole. Each session absorbs a header after the Jolt standalone prefix and checks a further two-word message and one challenge. The Rust program regenerates the header, validates each encoded work word and independently computes the digest of every field including the continuation. It also runs the ordinary writer when the work price is at most 12 bits. Sample one at target 120 includes a digest of each expansion, reproduced independently by host tensor products. The long counter cases expand a binary equality mask per panel. The short one expands a common row vector and all 662 available tags, excluding tag zero. Scalar tensor cases write just the requested coefficients.

- `arity` uses the five sensitivity prices from I0207, updated for the panel count.
- `affine` uses one for four independent affine draws and seventeen for the tagged binary masks. This assumes fixed errors and separate accounting for all later claims, as in F0945 and F0175.
- `short` uses the conditional degrees in F1455. The four scalar degrees are 6, 7, 6 and 5. The common row and tag degree is 13.

[Profiles](../../results/device-tags/profiles.csv) cover these seven sites only. The means of first hits depend on the sampled public prefixes. Search jobs stop at the least successful nonce. The ideal trials column uses the geometric mean waiting time 2^w per positive price w.

## Product checks

At a panel of mass M, assign M/2 occurrences to zero and then assign M/65536−1 to every even row and one to every odd row. At row zero either bit gives the same factor z. Thus each plane product is the product of two terms, each either z^32768 or a fixed product of distinct factors on one parity. This host calculation uses no tree. The direct path extracts the count bit when forming a product of four or eight. The materialized path first writes a 16-bit index or zero. Each subsequent level occupies a new segment. Every run checks every plane root. Reported bytes are logical array sizes for one forest. [O0067](../../../../research/observations/O0067-count-levels.md) lists exclusions.
