# Qwen3 communication controls

See [the prefix accounting](../../../../research/observations/O0316-public-prefix.md) and [hidden row shapes](../../../../research/observations/O0317-row-return.md). Use Python 3 with NumPy, the Zstandard CLI and the matching CPU reader. This is a trusted replay tool. Never decompress an untrusted stream with it.

```sh
base=bench/akita-opening-chain/research/qwen3-packet
python3 -B "$base/boundaries.py" "$inputs/device.reg"
python3 -B "$base/disclosure.py" "$raw" "$inputs" "$verify"
python3 -B "$base/transport.py" "$raw" "$inputs" "$verify" "$review" "$reader" "$scratch"
```

[boundaries.py](boundaries.py) needs only the pinned 1,018,103-byte registration in the strict example. It recomputes the mass increments, enumerates both endpoints of all direct and interior cells, compares the [existing coverage](../../results/head-directory/directory.csv), and accounts for the reader's range and early trace shapes.

The other two commands take the same local run 69 files used for the [paired reader](../qwen3-soundness/paired_reader.py). Set raw to the flat results with label-index.proof files, inputs to the stage containing bench.json, device.reg, pin and each .ids, verify to the per-packet JSON profiles from the paired reader, review to the earlier four-field request plan, reader to the executable and scratch to a new temporary directory. The plan has control, name, file and input fields and the last field is a path to the original JSON request. Existing [accepted digests](../../results/qwen3-soundness/paired/verified.csv) must match before analysis. Private working copies of large packets are outside Git.

[disclosure.py](disclosure.py) parses only the bytes before the first challenge. It reconciles the application and native frames from the reader counters. In [first-lane.csv](../../results/qwen3-packet/first-lane.csv) the elapsed time for each phase includes work since the previous tick. For a pair only the first replay is counted. The [cell table](../../results/qwen3-packet/cells.csv) records measured values. Wide counts widths greater than 65536. Subcell counts actual distances of 65536 or more. Extra bits sums the fixed length subindex required by each width.

[transport.py](transport.py) emits ten separate compressed channels with original row order recoverable from the request, copies the common suffix unchanged and uses the same inverse for the three front ends. Only the offline example is kept in scratch. All 18 reconstructed packets must compare equal and pass the same command with the same report. Zstandard level 7, version 1.6.0 and one worker were used. The proof transcript is always the decoded packet.

For [the QKV cover](../../../../research/observations/O0323-carry-cover.md) use the same files after disclosure.py.

```sh
python3 -B bench/akita-opening-chain/research/qwen3-packet/carries.py "$raw" "$inputs" "$verify"
```

The first pass counts signed high digits per channel and time. The tile sweep ranks disjoint consecutive groups by total count, assigning complete groups to fixed slot budgets. The static channel experiment includes unoccupied zero-count columns if needed to complete the training budget. The selection digest covers the sorted active part of the case-specific choice as little-endian 32-bit indices.

For the [direction-slack comparison](../../../../research/intents/I0620-direction-slack.md), use the same three inputs from run 69. The script checks both score signs and the exact 14-word encoding against all previously accepted direction records. It records [one row per request](../../results/qwen3-packet/direction-slack.csv), including repeated requests in other formats. The proposed length concerns only the public direction records.

```sh
python3 -B "$base/slacks.py" "$raw" "$inputs" "$verify"
```

For the [Gate tail counts](../../../../research/observations/O0329-gate-gaps.md), run the following after disclosure.py. A width includes every live lane in its block, with zero gaps in unused lanes. The readback also covers empty lists, both signed endpoints and the jump over the dense interval.

```sh
python3 -B "$base/gaps.py" "$raw" "$inputs" "$verify"
```

For [the interval cover](../../../../research/observations/O0338-gate-cover.md) run the following after gaps.py. The scan uses the same run 69 receipts. The upper five bits of the four-byte field give the exponent, the next five the core in units of 131072, and the low 22 bits the number of announced blocks. The digest covers this field followed by the canonical gap bytes.

```sh
python3 -B "$base/cover_blocks.py" "$raw" "$inputs" "$verify"
```

For [the stride bounds](../../../../research/observations/O0343-hidden-stride.md) use the same run 69 receipts after generating direction-slack.csv. Run with assertions enabled. The program also checks the public bounds over every eligible integer stride independently of the histories.

```sh
python3 -B "$base/stride.py" "$raw" "$inputs" "$verify"
```

For [O0348](../../../../research/observations/O0348-exterior.md) use the original signed lists with the same arguments as the dyadic cover. The script also reads the archived run 86 lengths and the registered public constants.

```sh
python3 -B "$base/exterior.py" "$raw" "$inputs" "$verify"
```
