"""Independent parser and reversible hierarchy for signed high channels."""
MASK = 68352
START = 114 * 128
SIZES = (MASK, (MASK+7)//8, (MASK+63)//64, (MASK+511)//512)


def pack(mask):
    assert len(mask)==MASK
    parts = []
    for size in SIZES[1:]:
        parts.append(bytes(v for v in mask if v))
        flags = bytearray(size)
        for j,v in enumerate(mask):
            if v:
                flags[j//8] |= 1 << (j%8)
        mask = flags
    return bytes(mask)+b"".join(reversed(parts))


def unpack(buf):
    end = SIZES[-1]
    data = buf[:end]
    assert len(data)==end
    for size in reversed(SIZES[:-1]):
        mask = bytearray(size)
        for i,v in enumerate(data):
            while v:
                j = 8*i+(v & -v).bit_length()-1
                assert j<size and end<len(buf) and buf[end]
                mask[j] = buf[end]
                end += 1
                v &= v-1
        data = mask
    assert pack(data)==buf[:end]
    return bytes(data),end


def windows(data,t):
    mask,start = unpack(data)
    regular = bytearray(mask)
    assert not any(mask[:128])
    carries = 0
    for i in range(28):
        k = START+(i*120+48)*16
        assert not any(mask[k+(256 if t==1024 else 0):k+384])
        carries += int.from_bytes(mask[k:k+256],"little").bit_count()
        regular[k:k+256] = bytes(256)
    n = int.from_bytes(regular,"little").bit_count()
    end = start+(n+1)//2
    assert len(data)>=end
    tags = [v >> b & 15 for v in data[start:end] for b in (0,4)]
    assert not any(tags[n:]) and all(tags[:n])
    steps = iter(tags[:n])
    prior = {}
    slots = links = 0
    for j in range(114):
        flags = int.from_bytes(regular[128*j:128*(j+1)],"little")
        row = {}
        while flags:
            c = (flags & -flags).bit_length()-1
            row[c] = next(steps)
            slots += row[c].bit_count()
            flags &= flags-1
        if j%2==0:
            links += sum((v & prior.get(c,0)).bit_count() for c,v in row.items())
            prior = row
    slots += sum(v.bit_count() for v in steps) + 8*carries
    width,bits = {64:(4,19),256:(6,21),1024:(12,24)}[t]
    assert slots+4*171<=width*4096 and (slots+links)*t//4<=1<<bits
    return mask,start,end,slots,links,carries
