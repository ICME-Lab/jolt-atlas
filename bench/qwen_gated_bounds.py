"""Calculate public, checkpoint-specific upper bounds for gated MLP outputs."""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def ceildiv(a, b):
    return (a + b - 1) // b


def ceilroot(a):
    v = math.isqrt(a)
    return v + (v * v < a)


def main():
    parser = argparse.ArgumentParser(description="Bound Qwen3 gated outputs from checkpoint weights")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", type=int, nargs=2, action="append", metavar=("NORM", "GATE"))
    args = parser.parse_args()
    profiles = list(map(tuple, args.profiles or [])) or [(16, 10), (14, 10), (14, 8), (14, 6)]
    if any(norm < 1 or not 1 <= gate <= 10 for norm, gate in profiles):
        parser.error("norm bits must be positive and gate bits must be between 1 and 10")
    path = args.checkpoint
    cfg = json.loads((path / 'config.json').read_text())
    f = path / 'model.safetensors'
    with f.open('rb') as stream:
        n = struct.unpack('<Q', stream.read(8))[0]
        header = json.loads(stream.read(n))
    h = cfg['hidden_size']
    q = 1024
    epsilon = round(cfg['rms_norm_eps'] * q * q * 4096)
    if epsilon < 31**2:
        parser.error("the 32/31 RMSNorm error bound requires an integer root of at least 31")
    def weight(name):
        entry = header[name + '.weight']
        assert entry['dtype'] == 'BF16'
        raw = np.memmap(f, mode='r', dtype='<u2', offset=8 + n + entry['data_offsets'][0],
                        shape=tuple(entry['shape']))
        values = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return np.floor(values * q + 0.5).astype(np.int64)

    # Use the established norm-to-integer-root bound and a signed 24-bit
    # activation bound. The existing gate/up range checks give an additional cap.
    records = {profile: [] for profile in profiles}
    for i in range(cfg['num_hidden_layers']):
        layer = f'model.layers.{i}.'
        gain = weight(layer + 'post_attention_layernorm')
        w = weight(layer + 'mlp.gate_proj')
        v = weight(layer + 'mlp.up_proj')
        a, b = w * gain[None], v * gain[None]
        constants = []
        for left, right, w1, v1 in zip(a, b, np.abs(w).sum(axis=1), np.abs(v).sum(axis=1), strict=True):
            maximum = max(int(np.abs(left).max()), int(np.abs(right).max()))
            if h * maximum**2 < 1 << 63:
                a2, b2, ip = map(int, (left @ left, right @ right, left @ right))
            else:
                exact = [(int(x), int(y)) for x, y in zip(left, right, strict=True)]
                a2 = sum(x*x for x, _ in exact)
                b2 = sum(y*y for _, y in exact)
                ip = sum(x*y for x, y in exact)
            constants.append((ceilroot(a2), ceilroot(b2), abs(ip), int(w1), int(v1)))
        for s, gate in profiles:
            r = ceilroot(h) * (ceildiv(32 * q, 31) + ceildiv(1 << 23, 2 << s))
            gate_unit = 1 << (10 - gate)
            clamp = (((1 << 19) - gate_unit) * (1 << 19) + q // 2) // q
            widths = []
            bound = 0
            for na, nb, ip, w1, v1 in constants:
                ea = ceildiv(w1 + q * gate_unit, 2 * q)
                eb = ceildiv(v1 + q, 2 * q)
                # Bound |dot(a,z)*dot(b,z)| using the norm and inner product of a,b.
                cross = ceildiv(r * r * (na * nb + ip), 2 * q**4)
                total = cross + ceildiv(r * (na * eb + nb * ea), q**2) + ea * eb
                out = min(clamp, ceildiv(total, q))
                widths.append(out.bit_length() + 1)
                bound = max(bound, out)
            bits = bound.bit_length() + 1
            records[s, gate].append(dict(norm=s, gate=gate, layer=i+1, bound=bound, signed_bits=bits,
                                         uniform_saved_rows_per_token=(8 - (bits + 3) // 4) * len(widths),
                                         channel_saved_rows_per_token=sum(8 - (n + 3) // 4 for n in widths)))
    rows = [row for profile in profiles for row in records[profile]]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
