"""Generate the producer substitutions within a scratch copy of I0565."""
from pathlib import Path
import sys
src=Path(sys.argv[1])/'src'
def read(name):
    global path
    path=src/name
    return path.read_text()
def save(s):
    path.write_text(s.rstrip()+'\n')
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def span(s,a,b,x=''):
    i=s.index(a)
    return s[:i]+x+s[s.index(b,i):]
save(read('data.rs').split('// With integer inputs')[0])
s=read('main.rs')
s=replace(s,'let f: Vec<f32> = w.par_iter().map(|&x| f32::from(x)).collect();','let f: Vec<f32> = w.par_iter().map(|&x| f32::from(x)).collect(); gpu::init(&w,&f);')
s=replace(s,'backend, group, w, f','backend, group, w')
s=replace(s,'backend, group, _, _','backend, group, _')
s=replace(s,'if let Some((_, _, _, f)) = &source','if author')
s=replace(s,'Some(project(&p, f)?)','Some(gpu::project(&p))')
s=replace(s,'let warm = elapsed(start);','let warm = elapsed(start); if author {gpu::report();}')
save('mod gpu;\n'+s)
s=read('ops.inc')
s=replace(s,'    let mut levels = Vec::new();','    if let Some(v) = words { return gpu::product(ch,first,bits,z,v); }\n    let mut levels = Vec::new();')
save(s)
s=read('sum.rs')
s=span(s,'fn three(','fn exact(')
s=span(s,'// Compute W at','fn channel(')
save(s)
s=read('terms.rs')
s=replace(s,'let mut z = [E::zero(); K];','')
s=span(s,'                    if let Some(r) = r {','                }\n            }\n            if r.is_some() {')
s=replace(s,'                v.extend(z.iter()','                let z=gpu::direct(p.n,first,&t,&h);\n                v.extend(z.iter()')
s=replace(s,'    v: Vec<Cell>,','    v: gpu::Dense,')
s=span(s,'        let mut v = vec![];\n        if let Some(r)','        Ok(Self {','        let v=gpu::Dense::new(m,r,&full,&diff);\n')
s=span(s,'    fn pad(&mut self,','    fn finish(')
s=replace(s,'self.v.first().map(|a| a[0]).unwrap_or_default()','self.v.value()')
save(s)
s=read('joint.rs')
s=replace(s,'let mut partial = vec![];', 'let mut partial = None;')
s=replace(s,'if let Some(w) = w {','if w.is_some() {')
s=replace(s,'partial = restore(&point, &mut pairs, &y, w);','partial = Some(gpu::restore(&point,&mut pairs,&y));')
s=replace(s,'final_rows(&partial,','gpu::final_rows(partial.unwrap(),')
s=replace(s,'d.pad(p);','d.v.pad(p);')
s=replace(s,'Main::Grouped(d) => narrow(&mut d.v, z),','Main::Grouped(d) => d.v.narrow(z),')
s=replace(s,'narrow(&mut d.v, z);','d.v.narrow(z);')
assert s.count('three(&d.v)')==2
save(s.replace('three(&d.v)','d.v.three()'))
