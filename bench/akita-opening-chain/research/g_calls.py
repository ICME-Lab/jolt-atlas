"""Active keys of section 11.2 for the eight-layer accepted-proof policy."""

from collections import defaultdict
import struct
import torch


def norm_keys(x, sigma, reciprocal, M, eps):
    # Five balanced limbs. Compute the nine coefficients before carrying.
    limbs = []
    for _ in range(5):
        digit = (x + 128) % 256 - 128
        limbs.append(digit)
        x = (x - digit) >> 8
    assert not x.any()
    sums = [
        sum(
            (u * v).sum(1)
            for i, u in enumerate(limbs)
            for j, v in enumerate(limbs)
            if i + j == s
        )
        for s in range(9)
    ]
    result = []
    for row, sig, r in zip(
        zip(*(s.tolist() for s in sums)), sigma.tolist(), reciprocal.tolist()
    ):
        v = sum(z << (8 * i) for i, z in enumerate(row))
        d = bytearray(v.to_bytes(10, "little"))
        carry = 0
        for z in row[:8]:
            carry = (carry + z) >> 8
            d.extend((carry + 2**47).to_bytes(6, "little"))
        a, b = sig % 2**24, sig >> 24
        lo, hi = r % 2**24, r >> 24
        low, high = a * b % 2**23, a * b >> 23
        l1 = v + eps - sig * sig
        rr = 2**M + sig // 2 - r * sig
        kap = (a * a + (low << 25) + l1 - v % 2**48 - eps) >> 48
        assert hi * b == 0
        d.extend([sig % 256 >> 1, sig & 1])
        for val, n in [
            (sig >> 8, 4),
            (l1, 5),
            (2 * sig - l1, 5),
            (low, 3),
            (high, 2),
            (kap + 4, 1),
            (r, 6),
            (lo * b + hi * a, 3),
            (rr, 5),
            (sig - 1 - rr, 5),
        ]:
            d.extend(val.to_bytes(n, "little"))
        assert len(d) == 99
        for i, m in [(9, 4), (58, 2), (59, 128), (63, 2), (76, 2), (79, 32)]:
            d[i] *= m
        result.extend(d)
    return torch.tensor(result)


def write_calls(net, notes, products, policy, path):
    calls = [
        line.split()[1:]
        for line in policy.read_text().splitlines()
        if line.startswith("call ")
    ]
    p = net.parameters
    t = torch.arange(65536)
    fs = torch.cat(
        (
            net.tables.sigmoid.long() << 17,
            ((t[:32768] - 16384).clamp(-127, 127) + 128) * 2**28 + 2**40,
        )
    )
    tables = dict(
        R16=t,
        R8=t[:256],
        FC=t + ((t - 32768).clamp(-2047, 2047) + 2048) * 2**28,
        FL=t + (net.tables.silu.long() + 4096) * 2**28,
        FS=t + fs,
    )
    with path.open("wb") as f:
        for group in range(2):
            keys = defaultdict(list)

            def add(name, value):
                keys[name].append(value.long().flatten())

            def shift(name, high, acc, q, k, bits):
                rem = acc + 2 ** (k - 1) - (q << k)
                assert ((rem >= 0) & (rem < 2**k)).all()
                add(name, (rem % 65536) << max(16 - k, 0))
                add(high, (rem >> 16) << (bits - max(k, 16)))

            for l in range(4 * group, 4 * group + 4):
                k = p.layers[l]

                def get(n):
                    return notes[n, l].long()

                def mat(n, e=None):
                    return products[n, l, e]

                for i, (n, stream, M, K, eps) in enumerate(
                    [
                        ("a", "x", k.M1, k.K1, p.eps1),
                        ("m", "x_mid", k.M2, k.K2, p.eps2),
                    ],
                    1,
                ):
                    x, r = get(stream), get(n + "_Rc")
                    add("ROW", norm_keys(x, get(n + "_sigma"), r, M, eps))
                    shift(f"N{i}", f"N{i}H", x * r[:, None], get(n + "_w"), K, 32)
                    add(f"CN{i}", get(n + "_w") + 32768 + (get(n) + 2048) * 2**28)
                for n, s in [("q", k.kq), ("k", k.kk)]:
                    shift(
                        "QK",
                        "QKH",
                        net._rotary(mat("W" + n), l, 0),
                        get(n + "w"),
                        s,
                        32,
                    )
                    add("CQK", get(n + "w") + 32768 + (get(n) + 2048) * 2**28)
                shift("V", "VH", mat("Wv"), get("vw"), k.kv, 24)
                add("CV", get("vw") + 32768 + (get("v") + 2048) * 2**28)
                shift("O", "OH", mat("Wo"), get("x_mid") - get("x"), k.ko, 24)
                down = mat("Wd").clone()
                width = mat("Wg").shape[1]
                for name, raw, quot, s in [
                    ("G", "Wg", "gw", k.kg),
                    ("U", "Wu", "u", k.ku),
                ]:
                    shift(name, name + "H", mat(raw), get(quot)[:, :width], s, 24)
                if p.has_experts(l):
                    selected = get("e_star")
                    lr = get("lr")
                    mr = lr.gather(1, selected[:, None])
                    lw = (mat("Wr") + 2 ** (k.kr - 1)) >> k.kr
                    shift("LR", "LH", mat("Wr"), lw, k.kr, 24)
                    add("L3", 32 * (lw % 8))
                    add("CLR", (lw >> 3) + 32768 + ((lr >> 3) + 2048) * 2**28)
                    add("LT", 2 * (lr + 16384))
                    idx = torch.arange(lr.shape[1])
                    add("SEL", 128 * (selected[:, None] == idx))
                    add("DD", mr - lr - (selected[:, None] > idx).long())
                    add("MR", mr[:, 0] + 16384 + get("sc") * 2**17)
                    add("XR", get("sc")[:, None] * get("m") + 32768 - get("xr") * 65536)
                    for e in selected.unique().tolist():
                        rows = selected == e
                        down[rows] += mat("Wdr", e)
                        shift(
                            "G", "GH", mat("Wgr", e), get("gw")[rows, width:], k.kgR, 24
                        )
                        shift(
                            "U", "UH", mat("Wur", e), get("u")[rows, width:], k.kuR, 24
                        )
                nxt = notes["x", l + 1] if l < 7 else notes["x_last", None]
                shift("D", "DH", down, nxt - get("x_mid"), k.kd, 24)
                g0 = (get("gw") + 128) % 256 - 128
                gh = (get("gw") - g0) >> 8
                gc = (get("key") - g0) >> 8
                add("G0", g0 + 128)
                add("CG", gh + 49152 + (gc + 128) * 2**28 + 2**40)
                add("F", get("key") + 32768 + (get("s") + 4096) * 2**28)
                add("UT", get("u") + 32768)
            assert set(keys) == {s for _, _, *names in calls for s in names}
            for call, kind, *names in calls:
                a = torch.cat([v for n in names for v in keys[n]])
                table = tables[kind]
                rows = a % len(table)
                assert torch.equal(table[rows], a), call
                counts = torch.bincount(rows, minlength=len(table))
                print(
                    f"G={group} call={call} keys={len(a)} occupied={int((counts > 0).sum())}"
                )
                f.write(struct.pack("<II", len(a), len(table)))
                for v in [a, table, counts]:
                    v.numpy().astype("<i8", copy=False).tofile(f)


def attention_calls(net, notes, pairs, path):
    # Section 11.3, two query heads per KV head, four tiles of 16 tokens.
    assert len(pairs) == 32
    t = torch.arange(65536)
    exp = net.tables.softmax.long()
    u0 = len(exp) - 1
    assert exp[-1] == 0 and exp[-2] > 0
    smax = 128 * 2047**2
    step = 1 << net.parameters.layers[0].sh
    rho = 65536 - step
    nh = (4 * smax) // rho + 1
    cut = step * u0
    wh = t % 256 + (t >> 8) * 2**20
    table = cut - step + rho * ((t - u0) % nh) + 2**32 + (t >= u0 + nh) * int(rho // 2)
    table[:u0] = step * t[:u0] + exp[:u0] * 2**33
    ids = torch.arange(64)
    future = ids[:, None] < ids[None, :]
    active = ids[:, None] // 16 >= ids[None, :] // 16
    with path.open("ab") as f:
        for group in range(2):
            keys = defaultdict(list)
            for l in range(4 * group, 4 * group + 4):
                assert 1 << net.parameters.layers[l].sh == step
                for hk in range(2):
                    (_, score), (weight, acc) = pairs[
                        4 * l + 2 * hk : 4 * l + 2 * hk + 2
                    ]
                    score = score.view(64, 2, 64)
                    weight = weight.view_as(score)
                    maximum, ib = score.masked_fill(future[:, None, :], -(2**60)).max(
                        -1
                    )
                    diff = (
                        maximum[:, :, None]
                        - score
                        + future[:, None, :] * (2 * smax + cut)
                    )
                    assert not weight.transpose(1, 2)[future].any()
                    df = diff.transpose(1, 2)[active].flatten()
                    ew = weight.transpose(1, 2)[active].flatten()
                    # For each head, the two unused M addresses each hold 16x16 cells.
                    df = torch.cat((df, torch.full((1024,), cut)))
                    ew = torch.cat((ew, torch.zeros(1024, dtype=torch.long)))
                    flag = (df >= cut).long()
                    rm = torch.where(flag.bool(), step + (df - cut) % rho, df % step)
                    keys["KR"].append(rm % 256 + (rm >> 8) * 2**20 + flag * 2**40)
                    keys["KFD"].append(df - rm + flag * 2**32 + ew * 2**33)
                    z = weight.sum(-1, keepdim=True)
                    o = notes["o", l].view(64, 2, 2, 128)[:, hk]
                    rem = 2 * acc.view_as(o) + z - 2 * z * o
                    comp = 2 * z - 1 - rem
                    assert (z > 0).all() and (rem >= 0).all() and (comp >= 0).all()
                    keys["R16"].extend(
                        [
                            rem.flatten() % 65536,
                            comp.flatten() % 65536,
                            ((ids[:, None] - ib) * 1024).flatten(),
                        ]
                    )
                    keys["WH"].append(((rem >> 16) + (comp >> 16) * 2**20).flatten())
            for name, tab in [
                ("KR", wh + (t >= step) * 2**40),
                ("KFD", table),
                ("R16", t),
                ("WH", wh),
            ]:
                a = torch.cat(keys[name])
                values, inverse = torch.sort(tab)
                ix = inverse[torch.searchsorted(values, a)]
                assert torch.equal(tab[ix], a)
                counts = torch.bincount(ix, minlength=len(tab))
                print(
                    f"A={group} call={name} keys={len(a)} occupied={int((counts > 0).sum())}"
                )
                f.write(struct.pack("<II", len(a), len(tab)))
                for v in [a, tab, counts]:
                    v.numpy().astype("<i8", copy=False).tofile(f)
