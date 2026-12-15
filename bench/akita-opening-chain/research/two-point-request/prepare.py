"""Install I0218 after split-checks/prepare.py in a disposable project."""
import shutil,sys
from pathlib import Path
from plan import install
here=Path(__file__).resolve().parent
old,work=map(Path,sys.argv[1:])
work.mkdir(parents=True)
for f in ['Cargo.toml','Cargo.lock']: shutil.copyfile(old/f,work/f)
src=work/'src'
shutil.copytree(old/'src',src)
install(src)

def replace(s,before,after):
    assert s.count(before)==1,(before,s.count(before))
    return s.replace(before,after)
def span(s,begin,end,new):
    i=s.index(begin)
    j=s.index(end,i)
    return s[:i]+new+s[j:]

# Both schedules use the short tensor even when no extended gaps occur.
for file in ("tensor.inc", "counts.inc"):
    p=src/file
    p.write_text(replace(p.read_text(), "split().name.ends_with('t')",
        '(split().name.ends_with(\'t\') || split().name=="w1g1-twin")'))

# Keep the same stage IDs. A depth d in the old proof becomes d+1
# before the final level, so the base of that loop is one lower.
p=src/'residual.rs'
s=p.read_text()
a=s.index('fn descend(')
b=s.index('fn product(\n',a)
upper=s[a:b].replace('fn descend(', 'fn paired_descent(').replace('x.len()..n {','x.len()..n-1 {')
upper=replace(upper,'quad_products(leaves.ok_or("missing checkpoint words")?, shifts)',
              'twin_cells(leaves.ok_or("missing checkpoint words")?,shifts,2)')
s=span(s,'fn product(\n','    let len = group.len().next_power_of_two();','''fn product(
    ch:&mut impl ProofChannel, j:usize, n:usize, group:&[Step], shifts:[E;2], weighted:bool,
) -> Result<(End,Vec<E>)> {
''')
s=span(s,'    let (x, claim, root) = if pad {','    Ok((\n        End {','''    if !pad || shifts.contains(&E::zero()) {return Err("paired padded stages".into());}
    let (x,v,mut root,z)=twin_scalar(ch,100,n+8,&shifts,leaves.as_deref(),false,None)?;
    let dummy=((64-STAGES) as u64) << (n+2);
    for j in 0..2 {
        root[j]*=power(shifts[j],dummy).inverse().ok_or("zero stage product")?;
    }
    // Preserve the old End interface, which consumes shifts[0]-claim.
    let claim=v+shifts[0]-z[0];
''')
a=s.index('        let z = match ShiftWork::read()?')
s=span(s[:a]+s[a:],'        let z = match ShiftWork::read()?','        let mut ends = vec![];','''        let extra=pending.as_ref().and_then(|r|r.high.early_shifts)
            .ok_or("missing paired residual shifts")?;
        let z=[extra[0],extra[2]];
        let mut acc=vec![E::one();2];
''')
s=replace(s,'CountRead::together(ch, &hist, &totals, &vec![z; acc.len()], &acc, prover)?',
          'twin_counts(ch,&hist,&totals,&z,&acc,prover)?')
s=replace(s,'if !self.counted && acc[0] != eval_hist(&self.hist, z) {','if !self.counted {')
s=replace(s,'goal += common * (z - e.claim);','goal += common * (z[0] - e.claim);')
p.write_text(s+'\n'+upper+'\n'+(here/'scalar.inc').read_text())

p=src/'leaves.inc'
s=p.read_text()
a=s.index('fn resume_products(')
head,s=s[:a],s[a:]
s=replace(s,'let bits = (words.len() / 8 / shifts.len()).ilog2();\n    debug_assert_eq!(words.len(), 4 << x.len());',
    '''let length=4usize << x.len();
    if length!=words.len() && length!=2*words.len() {return Err("paired checkpoint size".into());}
    let bits=(length/8/shifts.len()).ilog2();''')
s=replace(s,'&words[i * 8..][..8]','&words[i * 8 % words.len()..][..8]')
s=replace(s,'''let v = words
        .par_chunks_exact(8)
        .with_min_len(1024)
        .enumerate()
        .map(|(i, p)| {''','''let v = (0..length/8).into_par_iter().with_min_len(1024).map(|i|{
            let p=&words[8*i % words.len()..][..8];''')
p.write_text(head+s)

p=src/'budget.inc'
s=p.read_text()
s=replace(s,'    pending: bool,','    pending: bool,\n    qa: bool,')
s=replace(s,'            pending: false,','            pending: false,\n            qa: section==1,')
s=replace(s,'if !schedule.joint','if !matches!(split().name,"w1g1-twin"|"w1g1-twingt") || !schedule.joint')
s=replace(s,'application/prices/v1','application/paired-prices/v1')
s=replace(s,'let explicit = [early_loss(), late_loss()].contains(&(d as usize));',
          'let explicit=self.qa && matches!((stage,round),(0,1)|(12500,2));')
s=replace(s,'|| ![early_loss(), late_loss()].contains(&(d as usize))','|| !self.qa || d!=1')
s=replace(s,'return Err("unexpected application shape".into());','''eprintln!("schedule expected {stage} {round} {elements}, got {} {} bytes {}",
                u32::from_le_bytes(e.site_id[12..16].try_into()?),
                u32::from_le_bytes(e.site_id[16..20].try_into()?),e.challenge_bytes);
            return Err("unexpected application shape".into());''')
p.write_text(s)

p=src/'norm_rows.inc'
s=p.read_text().replace('z: E,','z: [E;2],').replace('product: &mut E,','product: &mut [E;2],').replace('prod: &mut E)','prod: &mut [E;2])')
s=span(s,'        let (point, claim, root, _) = product_tree','            col: sc::equality','''        let (point,claim,root,mixed)=twin_scalar(ch,stage,b+N.ilog2() as usize,&z,src,false,None)?;
        for i in 0..2 {product[i]*=root[i];}
        Ok(Self {
            target:mixed[0]-claim,
''')
p.write_text(s)

p=src/'slots.inc'
s=replace(p.read_text(),'early_shifts: Option<[E; 2]>','early_shifts: Option<[E; 4]>')
s=span(s,'        let z = match ShiftWork::read()?','        let mut leaves = self.words.', '''        let extra=reads.early_shifts.ok_or("missing paired slot shifts")?;
        let shifts=[extra[1],extra[3]];
''')
s=span(s,'        let (x, h, root, _) = product_tree','        let cut = self.lanes()', '''        let (x,h,root,mixed)=twin_scalar(ch,12001,n.ilog2() as usize,&shifts,leaves.as_deref(),false,None)?;
        for j in 0..2 {
            if eval_hist(&self.hist,shifts[j])!=root[j] {return Err("paired high histogram".into());}
        }
        let z=mixed[0];
''')

# These stand-alone fixtures enter after the early challenge. Supply
# the two slot shifts to both the writer and reader, including bad reads.
tests=s.index('fn high_queries()')
assert s[tests:].count("SlotReads::default()")==4
p.write_text(s[:tests]+s[tests:].replace("SlotReads::default()",
    "SlotReads { early_shifts: Some([el(1), el(271), el(2), el(443)]), ..SlotReads::default() }"))

# Preserve the local block bits at the mixed-depth cut. The high copy
# bit t is kept separately after the last local address bit.
p=src/'cut.inc'
s=p.read_text()
a=s.index('fn upper_proof(')
b=s.index('fn lower_proof(',a)
u=s[a:b].replace('fn upper_proof(', 'fn twin_cut(')
u=replace(u,'let n = top + 2;', 'let n = top + 3;')
u=replace(u,'n + 1, 2 + split().windows.ilog2() as usize, false','n+1,3,false')
u=replace(u,'let mut taps = vec![[[E::zero(); 2]; 4]; layout.len()];','let mut taps = vec![[[E::zero(); 2]; 8]; layout.len()];')
u=replace(u,'        14700,','        14699,')
u=replace(u,'for (i, q) in slots[..p.groups].iter_mut().enumerate() {','''for (k,q) in slots[..2*p.groups].iter_mut().enumerate() {
                    let i=(k%p.groups)+4*(k/p.groups);''')
u=replace(u,'    let mut pairs = vec![];','    let t=x[top+2];\n    let mut pairs = vec![];')
u=replace(u,'weights.iter().zip(&slots).fold(E::zero(), |s, (w, v)| s + *w * v[b])',
          'weights.iter().enumerate().fold(E::zero(),|s,(i,&w)|s+w*interpolate(slots[i][b],slots[i+p.groups][b],t))')
u=replace(u,'chi(&x[top + g..],','chi(&x[top + g..top+2],')
u=replace(u,'        out.push(Restart { point, pair: *q });','        point.push(t);\n        out.push(Restart { point, pair: *q });')
p.write_text(s+'\n'+u)

p=src/'packed.inc'
s=span(p.read_text(),'        let blocks = block_layout(t, roots.len()', '            // Fix every centered gap', '''        if roots.len()!=8 || acc.len()!=8 || !self.cut || self.pooling() || !self.wide {
            return Err("paired ranges layout".into());
        }
        let blocks=block_layout(t,4,self.joined,self.wide);
        let top=28-LOCAL_LEVELS;
        let layout=pieces(&blocks,top,LOCAL_LEVELS)?;
        let start=Instant::now();
        let cells=prover.then(||{
            let mut a=self.upper_cells(&roots[..4],top,LOCAL_LEVELS);
            a.extend(self.upper_cells(&roots[4..],top,LOCAL_LEVELS));
            a
        });
        let prepared=start.elapsed().as_nanos();
        let (products,restarts)=twin_cut(ch,top,&layout,cells)?;
        if products.len()!=acc.len() {return Err("paired range roots".into());}
        acc.copy_from_slice(&products);
        eprintln!("range cut {} cells {} upper {} units {}",LOCAL_LEVELS,prepared,
            start.elapsed().as_nanos()-prepared,restarts.len());
        for (i,(h,groups,calls)) in blocks.into_iter().enumerate() {
            let mut shifts=roots[h..h+groups].to_vec();
            shifts.extend_from_slice(&roots[h+4..h+4+groups]);
            let n=calls.iter().map(|c|c.len).sum::<usize>().ilog2() as usize;
            let words=prover.then(||self.range_buffer(&calls));
            let cut=&restarts[i];
            let (x,claim,_,mixed)=twin_scalar(ch,stage,n,&shifts,words.as_deref(),false,Some((&cut.point,cut.pair)))?;
            let z=dot(&mixed,&sc::equality(&x[n-groups.ilog2() as usize..]));
''')
p.write_text(s)

p=src/'late.inc'
s=replace(p.read_text(),'-> Result<BoundBins>','-> Result<(BoundBins,[E;2])>')
s=span(s,'        if let Some(w) = ShiftWork::read()?','        Ok(BoundBins {','''        ShiftWork::read()?.ok_or("paired work policy")?.charge(ch,"lookup",1)?;
        let draws=ext_challenges::<E,_>(ch,site(12500,2),4)?;
        let mu=draws[..2].to_vec();
        let z=draws[2];
''')
s=replace(s,'        Ok(BoundBins {','        Ok((BoundBins {')
s=replace(s,'            committed,\n        })','            committed,\n        },[draws[2],draws[3]]))')
p.write_text(s+'\n'+(here/'table.inc').read_text())

p=src/'fraction.inc'
s=replace(p.read_text(),'#[cfg(test)]\nimpl<T: Fn(usize)', 'impl<T: Fn(usize)')
a=s.index('fn fraction_rounds(')
b=s.index('#[cfg(test)]',a)
u=s[a:b].replace('fn fraction_rounds(', 'fn paired_fraction_rounds(')
u=replace(u,'x.len()..depth_bits {','x.len()..depth_bits-1 {')
p.write_text(s+'\n'+u+'\n'+(here/'fraction.inc').read_text())

p=src/'qa.rs'
s=span(p.read_text(),'        let (roots, extra) = if let Some(w)', '        let mut books = vec![];', '''        let slots=s.slots.as_ref().ok_or("missing bound slots")?;
        if t!=1024 || !self.d.norm || !self.late || self.chunked || !s.reciprocals
            || !self.joined || !self.d.counted || blocks!=4 || self.hist.len()!=4
            || slots.height()!=t || slots.extent()*slots.lanes()>early_loss() {
            return Err("paired comparison layout".into());
        }
        ShiftWork::read()?.ok_or("paired work policy")?.charge(ch,"early",1)?;
        let draws=ext_challenges::<E,_>(ch,site(0,1),12)?;
        let mut roots=draws[..4].to_vec();
        roots.extend_from_slice(&draws[6..10]);
        let extra=Some([draws[4],draws[5],draws[10],draws[11]]);
        let mut acc=vec![E::one();8];
''')
s=replace(s,'let mut row = RowCheck::ranges(ch, t, roots[0], self.norm.as_ref(), &mut acc[split().windows - 1])?;',
    '''let mut totals=[acc[0],acc[4]];
            let mut row=RowCheck::ranges(ch,t,[roots[0],roots[4]],self.norm.as_ref(),&mut totals)?;
            acc[0]=totals[0];
            acc[4]=totals[1];''')
s=span(s,'        let total =\n            |i: usize| (BODY / blocks)', '        columns::footprint("qa_ranges"', '''        let totals=(0..4).map(window_mass).collect::<Vec<_>>();
        pending.as_mut().ok_or("missing paired row")?.counts=
            twin_counts(ch,&self.hist,&totals,&roots,&acc,prover)?;
''')
s=replace(s,'        let mut deferred = None;\n','')
s=span(s,'        let (z, mut want, bins, mut late)', '        columns::footprint("qa_fractions"', '''        let bins=if prover {self.m.iter().filter(|&&v|v>0).count()} else {0};
        let late=Some(self.paired_lookup(ch,&weighted,beta,&mut tables,&mut books)?);
''')
p.write_text(s)
