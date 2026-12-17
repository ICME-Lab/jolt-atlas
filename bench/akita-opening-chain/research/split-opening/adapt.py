"""Extend the previous scratch source at the root only."""
import sys
from pathlib import Path
src=Path(sys.argv[1])/'src'
here=Path(__file__).resolve().parent
def edit(file,a,b):
    path=src/file
    s=path.read_text()
    assert s.count(a)==1,a
    path.write_text(s.replace(a,b))
if sys.argv[2]=='mac':
    (src/'gpu.rs').write_bytes((here/'local.rs').read_bytes())
    edit('main.rs','include!("shared.inc");','mod gpu;\ninclude!("shared.inc");')
    a='final_rows(&partial, &point[LOW..10])'
    b='gpu::halves(&partial,&point[LOW..10])'
else:
    edit('gpu.rs','call!(cuCtxSetCurrent,usize=>ctx);','call!(cuCtxSetCurrent,usize=>ctx); CONTEXT.set(ctx).unwrap();')
    with (src/'gpu.rs').open('a') as f:f.write((here/'device.rs').read_text())
    a='gpu::final_rows(partial.unwrap(), &point[LOW..10])'
    b='gpu::halves(partial.unwrap(),&point[LOW..10])'
edit('joint.rs',a,'if root::method()==0 {'+a+'} else {'+b+'}')
edit('main.rs','mod gpu;','mod gpu;\nmod root;')
edit('main.rs','&backend.import_source(cols)?,','&backend.import_source(cols.into_iter().enumerate().map(|(i,x)|root::Source(i,x)).collect::<Vec<_>>())?,')
edit('main.rs','let claim = PolynomialGroupClaims::new(point, values, group.committed_group)?;',
     'assert!(root::POINT.set(point.clone()).is_ok()); let claim = PolynomialGroupClaims::new(point, values, group.committed_group)?;')
(src/'root.rs').write_bytes((here/'root.rs').read_bytes())
