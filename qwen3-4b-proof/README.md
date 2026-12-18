# Qwen3-4B-Instruct-2507 with Akita

The [integer reference](../research/observations/O0354-head.md) is fixed at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. This application shares the pinned Akita dependency and signed planes of [qwen3-proof](../qwen3-proof/README.md). The applications have distinct model roots and transcript domains. The [specification](../specs/qwen3-4b-proof.md) lists what remains to check.

## Offline registration

Use the three BF16 shards and tokenizer.json of that revision. The converter checks all four digests before conversion and reads only the tensor metadata and bytes. It needs Python 3.11 or newer and NumPy. Set up the native dependency using `../qwen3-proof/device/build.sh host`. With that tree in place, from this directory run

```sh
python3 register.py /path/to/checkpoint work
cargo +1.99.1 build --locked --release --bin roots
cat work/weights.bin work/constants.bin | target/release/roots work/device.reg
```

The expected SHA-256 of `device.reg` is `2f34a93383be4aef1d4246ecfe2d0360c70d887ff4f72051b2d606bbb4e1886b`. Keep this value outside untrusted requests. The [reference manifest](../bench/akita-opening-chain/results/qwen3-4b/registration.json) records both input hashes and per-layer arithmetic bounds.

Each square of 512 rows by 512 columns has the hidden coordinate fastest. O and Down are transposed. Layer order is Q, K, V, O, Gate, Up, Down. The tied matrix occupies the first 1,485 tiles. Each layer adds 385. Extend by zero to four consecutive groups of 4,096 tiles. The 54 signed Up corrections are authenticated at their absolute indices. The 912,428-byte registration contains the 16-byte domain, the digest of the signed source, the immutable integer tables and four roots. Keep the model offline during independent verification.
