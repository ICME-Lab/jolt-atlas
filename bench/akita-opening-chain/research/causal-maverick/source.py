"""Retain the signed source under the two-block 423-polynomial plan."""
import subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
here=Path(__file__).resolve().parent
subprocess.run([sys.executable,'-B',str(here.parent/'norm-sums/source.py'),str(work)],check=True)
p=work/'src/bin/pool.rs'
src=p.read_text()
for a,b in [
    ('const M: usize = 342;', 'const M: usize = 423;'),
    ('const S: usize = 4096;', 'const S: usize = 8192;'),
    ('const B: usize = 4;', 'const B: usize = 2;'),
    ('&x[10..22]', '&x[10..23]'),('&x[22..]', '&x[23..]'),
    ('assert!(x.abs() <= 1 << 58);', 'assert!(x.abs() <= 3 << 57);'),
    ('        if first_key() {','''        if first_key() {
            // A negacyclic output coefficient visits this complete multiset once.
            for row in key.chunks_exact(S*D) {
                let mut norms = [0_u64; 3];
                for a in row {
                    let x = a.to_canonical_u64();
                    let y = (x >> 22) + ((x >> 21) & 1);
                    norms[0] += (x.wrapping_add(1 << 21) & 0x3fffff).abs_diff(1 << 21);
                    norms[1] += y & 0x1fffff;
                    norms[2] += y >> 21;
                }
                eprintln!("limb norms {:?}", norms);
                assert!(norms.into_iter().all(|u| u <= 3 << 42));
            }''')]:
    assert src.count(a)==1,a
    src=src.replace(a,b)
p.write_text(src)
p=work/'sparse.py'
src=p.read_text().replace('342-polynomial','423-polynomial').replace('I0263','I0264')
src=src.replace('=342,4,4096,1024','=423,2,8192,1024').replace('divmod(i,4)','divmod(i,B)')
src=src.replace('point[10:22],point[22:]','point[10:23],point[23:]')
p.write_text(src)
