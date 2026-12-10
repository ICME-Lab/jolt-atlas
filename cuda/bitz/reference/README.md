# World BitZ reference

The World BitZ subtree in [upstream/](upstream/) contains the reference prover
and verifier for the CUDA opening. Local commits disable the opening PoW before
Ligerito, bind ordered column totals through BLAKE3, and keep the codeword-fold
PoW in the 128-bit Ligerito profile.

Run `cuda/bitz/reference/verify.sh` from the repository root to test the
reference implementation. The CUDA proof checks are in
[`cuda/bitz/check.sh`](../check.sh).
