"""Instrument private copies only. Preserve the original nonce and transcript."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
b=Path(sys.argv[1])
cr=b/'akita/crates'
def edit(path,a,c):
    v=path.read_text()
    assert v.count(a)==1,(path,a)
    path.write_text(v.replace(a,c))
with (b/'build/Cargo.toml').open('a') as f:
    f.write('\n[patch.crates-io]\nspongefish = { path = "../spongefish" }\n')
with (b/'spongefish/src/lib.rs').open('a') as f:
    f.write('\n#[allow(missing_docs)] pub mod measure {\n'+(here/'scope.rs').read_text()+'\n}\n')
path=b/'spongefish/src/duplex_sponge.rs'
s=path.read_text()
for lane,verb,z in [(0,'absorb','input'),(4,'squeeze','output')]:
    lo=s.index('    fn '+verb+'(&mut self, mut '+z+':')
    hi=s.index('\n    }',lo)
    a=s[lo:hi]
    start='\n        let n = '+z+'.len(); let timer=crate::measure::enter(); let mut perms=0;'
    a=a.replace('-> &mut Self {','-> &mut Self {'+start).replace('self.permutation.permute_mut','perms+=1; self.permutation.permute_mut')
    assert a.count('perms+=1')==1
    s=s[:lo]+a.replace('\n        self\n','\n        self\n').removesuffix('        self')+f'        if RATE==136 {{crate::measure::count({lane},n,perms,timer);}}\n        self'+s[hi:]
path.write_text(s)
path=cr/'akita-transcript/src/lib.rs'
with path.open('a') as f:f.write('\npub use spongefish::measure;\n')
path=cr/'akita-types/src/transcript_grinding/replay.rs'
edit(path,'        work(state, bits)?;','''        let tick=akita_transcript::measure::start_work();
        work(state, bits)?;
        let nonce=state.narg_string()[start..].iter().rev().fold(0u64,|a,b|(a<<7)|u64::from(b&127));
        akita_transcript::measure::end_work(tick,site,bits,nonce,false);''')
edit(path,'        preview.grind(bits)?;','''        let tick=akita_transcript::measure::start_work();
        preview.grind(bits)?;
        akita_transcript::measure::end_work(tick,work_site,bits,u64::from(counter),true);''')
for fname,names in [('prove/fold/sumcheck',['stage1_sumcheck','stage2_sumcheck','stage3_sumcheck']),('prove/fold/mod',['commit_w_level']),('fold_grind',['fold_grind_live_replay'])]:
    path=cr/('akita-prover/src/protocol/'+fname+'.rs')
    for name in names:
        s=path.read_text()
        i=s.rindex('let ',0,s.index('"'+name+'"'))
        path.write_text(s[:i]+'let _measure=akita_transcript::measure::span("'+name+'");\n    '+s[i:])
path=b/'build/src/main.rs'
edit(path,'    let start = Instant::now();\n    ensure(\n        pin','''    let detailed=std::env::var_os("DETAIL").is_some();
    spongefish::measure::begin(detailed);
    let start = Instant::now();
    ensure(
        pin''')
edit(path,'    let binding = digest','    spongefish::measure::finish("app");\n    let binding = digest')
edit(path,'        proof = scheme.batched_prove','        spongefish::measure::begin(detailed);\n        let clock=Instant::now();\n        proof = scheme.batched_prove')
edit(path,'BasisMode::Lagrange)?;','''BasisMode::Lagrange)?;
        let duration=elapsed(clock);
        spongefish::measure::finish("opening");
        eprintln!("native,{duration}");''')
