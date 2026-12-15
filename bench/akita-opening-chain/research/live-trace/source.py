"""Specialize the pinned W13 external operation to the W16 trace geometry."""
from pathlib import Path
import sys,re
here=Path(__file__).resolve().parent
lib=here.parent
out=Path(sys.argv[1])
def edit(s,*changes):
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s
def between(s,start,end):
    i=s.index(start)
    return s[i:s.index(end,i)]
def cut(s,start,end):return s.replace(between(s,start,end),'')
cfg=(lib/'causal/layouts.rs').read_text()
base=cfg[:cfg.index('fn measure<')].replace('use std::fs;','')
base=base[:base.index('    fn schedule_family_name')]+'''    fn schedule_family_name() -> &'static str { "atlas_trace_pool" }
}
'''
original=(lib/'qwen-fold/main.rs').read_text()
plan=between(original,'fn catalog<','fn scalar(')
plan=edit(plan,('PolynomialGroupLayout::singleton(vars)','PolynomialGroupLayout::new(vars, M)'),
    ('policy.opening_basis_range.1 = 3;', 'policy.opening_basis_range = (3,3);'))
code=(lib/'model-opening/opening.rs').read_text()
code=cut(code,'// Reconstruct individual','impl ExternalInnerCommitmentOperation')
code=cut(code,'fn hash(','fn field(')
code=cut(code,'        let c = Instant::now();\n        direct','        Ok(images)')
code=cut(code,'    let h = fs::read("heights','    let scheme =')
code=cut(code,'        let raw = fs::read','        let vs =')
code=re.sub(r'\b30\b','24',code)
code=edit(code,('373;','194;'),('S: usize = 32768;', 'S: usize = 4096;'),('B: usize = 32;', 'B: usize = 4;'),
    ('use sha3::{Digest, Sha3_256};',''),('const TAG: &[u8] = b"I0233/full-registered-root/v1";',''),
    ('Signed<13>', 'Signed<16>'),('atlas_w13_gpu','trace_s16'),('full W13','trace S16'),
    ('t < 4095 || m <= t + 4095','t < 32768 || m <= t + 32768'),('(4095, 4095)','(32768, 32767)'),
    ('(D, 2, S, B, 1, 13, M)','(D, 2, S, B, 1, 16, M)'),
    ('        send(b"K");','        if first_key() {\n        send(b"K");'),
    ('        let bytes = receive(2 * M','        }\n        let bytes = receive(2 * M'),
    ('x[10..25]','x[10..22]'),('x[25..]','x[22..]'),('log_basis: 13,','log_basis: 16,'),
    ('4095 * 31','32768 * 31'),('let cat = fs::read("model.akita")?;', '''if args[1]=="plan" {
        catalog::<C>(vec![], "trace.akita", 24)?;
        return Ok(());
    }
    let cat = fs::read("trace.akita")?;'''),
    ('            let (seed, point, values) = statement();','            let raw=receive(256);\n            let (seed, point, values) = statement();'),
    ('    let start = Instant::now();\n    let backend =','    let backend ='),
    ('    let reg = backend.commit','    while receive(1) == b"C" {\n    let start = Instant::now();\n    let reg = backend.commit'),
    ('    send(&anchor(&bytes));\n    while receive(1) == b"O" {','    assert_eq!(receive(1),b"O");'),
    ('// I0233.', '// I0254.'))
code+='''fn first_key() -> bool {
    use std::sync::atomic::{AtomicBool,Ordering};
    static FIRST:AtomicBool=AtomicBool::new(true);
    FIRST.swap(false,Ordering::SeqCst)
}
'''
(out/'src/bin/pool.rs').write_text(base+plan+between(original,'fn coeff(','// The public model rows')+code)
