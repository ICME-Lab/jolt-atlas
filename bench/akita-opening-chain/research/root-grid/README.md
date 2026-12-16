# Inverse square-root bin coverage

From this directory use Python 3.12 and NumPy 2.5.5 with assertions enabled.

```sh
mkdir -p ../../results/root-grid
python3 -B enumerate_bins.py ../../results/root-grid
```

For each public shift u in 0 through 10 and scale m=2ʲ in 1 through 16384, [enumerate_bins.py](enumerate_bins.py) tests all 32768 odd-stride codes. Retain the nonempty floor-root intervals of [I0419](../../../../research/intents/I0419-root-grid.md). Check successive boundaries including the strict lower edge and the upper cutoff. Re-evaluate both ends using the forward rule, verifying grid mass and the relative perturbation bound. Test the polynomial used for the high-digit correction. All arrays have signed 64-bit elements. In particular endpoints fit within 2³¹ and their squares within 2⁶². The script reads no activations.

[Bin statistics](../../results/root-grid/bins.csv) give counts, inclusive root extremes, maximum root span, distinct residues, maximum energy span and bits needed for the largest squared slack. Root and energy spans count integers.
