# BitZ GPU commitment and opening on B300

CUDA build `c78eaeb6d`. One NVIDIA B300 SXM6 AC, driver 595.112.07. Inputs are already resident.

## Standalone commitment

The timed CUDA graph encodes the initial Ligerito codeword, constructs
the BLAKE3 Merkle tree, and binds the root and PCS parameters to the
transcript. The 100-bit profile also samples the OOD point, evaluates
the packed witness and absorbs that evaluation. Setup covers plan
construction and twiddles. Device time is the median of seven replays.
Resident memory is the CUDA allocation delta with input and plan live.

| Input | Rows × columns (log₂) | Profile | Setup (ms) | First (ms) | Commit (ms) | Resident (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.125 MiB | 13 × 7 | 100 | 5.05 | 0.18 | 0.14 | 8.0 |
| 0.125 MiB | 13 × 7 | 128 | 4.70 | 0.12 | 0.09 | 8.0 |
| 1 MiB | 16 × 7 | 100 | 5.53 | 0.20 | 0.15 | 10.0 |
| 1 MiB | 16 × 7 | 128 | 5.29 | 0.14 | 0.09 | 10.0 |
| 64 MiB | 17 × 12 | 100 | 6.73 | 1.37 | 1.32 | 232.0 |
| 64 MiB | 17 × 12 | 128 | 7.62 | 1.23 | 1.19 | 232.0 |
| 4 GiB | 14 × 21 | 100 | 8.10 | 90.30 | 90.26 | 14,348.0 |
| 4 GiB | 14 × 21 | 128 | 6.34 | 86.89 | 86.86 | 14,344.0 |
| 4 GiB | 21 × 14 | 100 | 12.58 | 90.32 | 90.26 | 14,348.0 |
| 4 GiB | 21 × 14 | 128 | 9.94 | 86.91 | 86.86 | 14,344.0 |

Both profiles matched World BitZ's Merkle root, OOD message
where applicable, and transcript continuation at 0.125 MiB, 1 MiB and 64 MiB.

## Opening with the 128-bit profile and fold-only PoW

These are separate opening replays with initialized commitment
artifacts. Device time is the median of five replays. The small
fixture's opening records and continuation matched World BitZ/Flock.

| Input | Rows × columns (log₂) | CUDA opening (ms) | Input GiB/s | Resident (MiB) |
| --- | --- | ---: | ---: | ---: |
| 64 MiB | 17 × 12 | 51.12 | 1.22 | 2,384.0 |
| 4 GiB | 14 × 21 | 1907.82 | 2.10 | 150,164.0 |
| 4 GiB | 21 × 14 | 1940.80 | 2.06 | 150,574.0 |
