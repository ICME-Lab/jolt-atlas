# Testing the public dual of the rotary map

Run in an unpacked [Maverick worker](../maverick-products/README.md) containing policy.txt, KL.bin and the matching integer_model package. Use NumPy, CPU PyTorch and Python with assertions enabled.

```sh
PYTHONPATH=. python3 -B /absolute/path/to/rotated-read/check.py
```

The [result](../../../../research/observations/O0091-rotated-read.md) uses one deterministic synthetic head at each shift. Full source weights and a GPU are unnecessary. [I0243](../../../../research/intents/I0243-virtual-low.md) considers an alternative that only stores high digits.
