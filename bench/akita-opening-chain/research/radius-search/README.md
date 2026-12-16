# Finding the normalized read on the host

Use Apple clang 17.0.0 (clang-1700.0.13.5) on arm64 with assertions enabled and a Python 3.10 or newer interpreter. Run the timer on its own. From this directory, WORK is an absolute scratch path.

```sh
set -e
r=../../results/radius-search
mkdir -p "$WORK" "$r"
nice -n16 clang++ -Wall -Wextra -Werror -O3 -std=c++20 search.cpp -o "$WORK/search"
nice -n16 "$WORK/search" checks > "$r/checks.csv"
nice -n16 "$WORK/search" time > "$r/time.csv"
python3 -B summary.py "$r"
```

[search.cpp](search.cpp) uses unsigned 128-bit squared norms and corrects an approximate square root by exact integer comparisons. It orders jumps by the preceding progress index on the divisor lattice. The terminal row is the last one whose energy fits. Each panel uses a fixed xorshift seed. Direct checks precede timing and the additional threshold check count goes to standard error. The clock covers each panel once per method per rotation, including the same hash of every time and output code. [summary.py](summary.py) compares panel medians and checks the output hashes.

See the [bracket](../../../../research/intents/I0452-radius-search.md), [formal bounds](../../../../research/Akita/RadiusSearch.lean) and [measurements](../../../../research/observations/O0174-radius-search.md).
