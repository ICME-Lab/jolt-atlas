# I0555 — compare sufficient bounds on one raw query

Use the [prime clock environment](../prime-clock/README.md) and keep [the inputs](../../results/prime-clock) in place.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -Bu screen.py "$WORK/live-moment"
python3 -B coverage.py
```

[screen.py](screen.py) runs the [earlier replay](../prime-clock/screen.py) on its six new gate policies and checks the U and Y hashes and earlier counts. The columns initial and local reuse the prior global and live tests. State uses a worst-case drive magnitude 4096g+1/2 per entry for the full head. Whole, quarter, block and prefix use upper integer norms for V through the end of the current 4096, 1024, 64 or 1-row block, including earlier blocks. Innov uses one U moment summed as unsigned integers and independently checked by summing row energies in unbounded integers. Both counts simultaneous whole and innov misses, all counts simultaneous whole and local misses. A suffix _nz restricts a count to nonzero l. Aggregates sum counts, minimize dmin and maximize each energy column. Exceptions lists the union of local misses and nonzero whole misses.

[coverage.py](coverage.py) uses those exceptions to price an optional moment and upper-bound the number of zero cases left over. It computes the fixed point of an integer ceiling bound on the jump clock, and an upper fixed point on unit. A zero in the cutoff column leaves that extra bound disabled. The optional policy can be selected from prover data. Any claimed cheaper path must still pass the actual proof. See [O0257](../../../../research/observations/O0257-live-moment.md).
