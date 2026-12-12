"""Adapt the pinned FlashProve CUDA header into the scratch build directory."""
import pathlib, sys
src = pathlib.Path(sys.argv[1])/'prover/hiding/tail_gam.cuh'
s = src.read_text()
s = s[:s.index('// Terms')] + '// Modified for Akita fp64 Ext2. Arithmetic supplied by ga.cu.\n' + s[s.index('template <int TAU>'):]
for old,new in [
    ('EDEG == 3','EDEG == 2'), ('three coordinates','two coordinates'),
    ('{0, 0, 0}', '{}'), (' | s[2]', ''), ('k3_mul(base, base)','square(base)'),
    ('k3_mul(power, base)','power * base')]:
    assert old in s
    s = s.replace(old,new)
pathlib.Path('ga-tail.cuh').write_text(s)
