"""I0722. Apply the high-coordinate folds independently to a staged family w."""
from pathlib import Path
import re,shutil,subprocess as sp,sys
if not __debug__:raise RuntimeError("enable assertions")
here=Path(__file__).resolve().parent
stage=Path(sys.argv[1]).resolve()
def build(arm,family):
    dst=stage/arm
    shutil.copytree(stage/'both',dst,symlinks=True,ignore=shutil.ignore_patterns('target'))
    def edit(name,*changes):
        file=dst/name
        data=file.read_text()
        for old,new in changes:
            if data.count(old)!=1:raise ValueError((file,old,data.count(old)))
            data=data.replace(old,new)
        file.write_text(data)
    def span(name,start,stop,body):
        file=dst/name
        data=file.read_text()
        i=data.index(start);j=data.index(stop,i)
        file.write_text(data[:i]+body+'\n'+data[j:])
    def include(name):return (here/name).read_text().rstrip()
    for name in ('src/device.rs','device/transcript.cuh','device/advice.cuh'):
        f=dst/name
        f.write_text(re.sub(r'Q3([a-z]{4})w([12])',r'Q3\g<1>'+family+r'\g<2>',f.read_text()))
    model=family in 'xz'
    trace=family in 'yz'
    widths=[8,0 if trace else 9,0 if model else 10]
    high=sum(widths)
    nmodel=1 if model else 737
    ntrace='1' if trace else 'trace_width'
    edit('src/device.rs',('io.draw(27)',f'io.draw({high})'),('[8, 9, 10][i]',str(widths)+'[i]'),
         (', trace_width, 737][i]',f', {ntrace}, {nmodel}][i]'),
         ('trace_width: usize,',('_' if trace else '')+'trace_width: usize,'))
    edit('device/transcript.cuh',('p.draw(27)',f'p.draw({high})'),('p.h.width(),737',('1' if trace else 'p.h.width()')+','+str(nmodel)),
         ('for(int i=0,j=0;i<3;j+=8+i,++i){','const int extra[]={'+','.join(map(str,widths))+'};\n    for(int i=0,j=0;i<3;j+=extra[i],++i){'),
         ('int(g.n)-8-i,8+i','int(g.n)-extra[i],extra[i]'))
    lin='device/linear.cuh'
    extra=include('slots.cuh')
    if not model:extra=extra[extra.index('G void slot_dot'):]
    edit(lin,('inline Projection matrix(',extra+'\ninline Projection matrix('))
    if model:
        edit(lin,('point=p.grab(20);','point=p.grab(30);'))
        span(lin,'    auto y=p.emit(M);','    GPU(cudaGetLastError());',include('model.cu.in'))
        span('src/matrix.rs','    let mut values = vec![E::zero(); M];\n    io.fields(&mut values)?;',
             '    let mut reads = Vec::with_capacity(867);',r'''    let slots = rounds(io, &mut goal, 10, 2)?;
    let basis = eq(&slots);
    let physical = io.field(E::zero())?;
    let values = vec![physical];
    let gamma = io.coin();
    f.goal += gamma * goal;
    let mut logical = physical;
    for &(i, delta) in &c.corrections {
        logical += scale(basis[i/TILE] * r[i/K%K] * q[i%K], i64::from(delta));
    }''')
        edit('src/matrix.rs',('gamma * q[K - 1] * tag','gamma * q[K - 1] * basis[1023] * tag'),
             ('let mut w = logical[read.tile];','let mut w = logical * basis[read.tile];'),
             ('w += z * logical[read.tile + 3];','w += z * logical * basis[read.tile + 3];'),
             ('point.extend(rows);\n    Ok(Query { point, values })\n}\n\npub fn finish(',
              'point.extend(rows);\n    point.extend(slots);\n    Ok(Query { point, values })\n}\n\npub fn finish('))
    if trace:
        edit('device/moments.cuh',('batch<2>(p,table,cols,p.h.b+8,true,table+n);',
             '''batch<2>(p,table,cols,p.h.b+8,Moment,table+n);
    if(!Moment&&p.h.b%2)copy(p,table,table+n,2*cols);'''))
        span(lin,'    if(h.compact)compact_product<false>(p,table);','    GPU(cudaGetLastError());',include('trace.cu.in'))
        edit('src/linear.rs',('        let last = batch::streamed(io, ids.len()',include('terminal.rs.in')+'\n        let last = batch::streamed(io, ids.len()'))
    sp.run(['cargo','+1.99.1','fmt','--all'],cwd=dst,check=True)
for a,d in [('model','x'),('trace','y'),('joint','z')]:
    build(a,d)
