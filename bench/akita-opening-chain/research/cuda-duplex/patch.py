"""Substitute only the single-state permutation in the pinned duplex."""
from pathlib import Path
import sys

src, dest = map(Path, sys.argv[1:])
s = src.read_text()
signature = '__device__ __forceinline__ uint64_t keccak('
start = s.index(signature)
end = s.index('struct DuplexWarp')
body = s[start:end]
orig = body.replace('keccak(', 'subgroups(')
a = body.index('    // Five lanes')
b = body.index('    const unsigned source')
body = body[:a]+'''    const unsigned near = (lane+5)%25, far = (lane+10)%25, last = (lane+20)%25;
'''+body[b:]
a = body.index('        const uint64_t lo')
b = body.index('        const uint64_t c =')
body = body[:a]+'''        const uint64_t pair = v ^ lane_word(v, near);
        const uint64_t parity = pair ^ lane_word(pair, far) ^ lane_word(v, last);
'''+body[b:]
assert body.count('lane_word(')==8 and '__reduce_xor_sync' not in body
dest.write_text(s[:start]+orig+body+s[end:])
