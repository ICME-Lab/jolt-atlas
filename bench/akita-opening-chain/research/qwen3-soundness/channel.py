"""Trace challenge boundaries, work parameters and counts on a staged reader."""
import csv, hashlib, json, os, shutil, subprocess as sp, sys
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
app,spg,work,reg,plan,raw,report,dest=map(lambda f:Path(f).resolve(),sys.argv[1:])
work.mkdir(exist_ok=True,parents=True)
src=work/'app'
vendor=work/'spongefish'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def patch(file,edits):
    s=file.read_text()
    for before,after,num in edits:
        assert s.count(before)==num,(file,before)
        s=s.replace(before,after)
    file.write_text(s)
def build():
    # Only the diagnostic copy has an alternate source for the same package.
    src.mkdir()
    shutil.copytree(spg,vendor)
    (src/'build').mkdir()
    shutil.copytree(app/'build/akita',src/'build/akita')
    patch(src/'build/akita/crates/akita-types/src/transcript_grinding/replay.rs',[
        ('        verifier_context(state, nonce_record);',
         '''        verifier_context(state, nonce_record);
        eprintln!("work {kind:?} {bits} {} {site:?}", entry.nonce_bits);''',1),
        ('        verifier_context(state, check_record);',
         '''        eprintln!("passed");
        verifier_context(state, check_record);''',1)])
    for k in ('src','native'):shutil.copytree(app/k,src/k)
    for k in ('Cargo.toml','Cargo.lock','build.rs'):shutil.copyfile(app/k,src/k)
    stanza='name = "spongefish"\nversion = "0.8.0"\n'
    old=stanza+'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "62560b5029264a655fc461a0ecadc4d24862799190897d3225b3272b7a3f13b7"\n'
    patch(src/'Cargo.lock',[(old,stanza,1)])
    with (src/'Cargo.toml').open('a') as f:
        f.write('\n[patch.crates-io]\nspongefish = { path = "../spongefish" }\n')
    turn='self.permutation.permute_mut(&mut self.permutation_state);'
    patch(vendor/'src/duplex_sponge.rs',[
        ('        self.squeeze_pos = RATE;','        self.squeeze_pos = RATE;\n        trace_size("A", WIDTH, RATE, input.len());',1),
        ('\n        self.absorb_pos = 0;','\n        self.absorb_pos = 0;\n        trace_size("S", WIDTH, RATE, output.len());',1),
        (turn,'trace_size("P", WIDTH, RATE, 1); '+turn,2)])
    with (vendor/'src/duplex_sponge.rs').open('a') as f:
        f.write('''
fn trace_size(tag: &str, w: usize, r: usize, len: usize) {
    extern crate std;
    std::eprintln!("duplex {tag} {w} {r} {len}");
}
''')
    patch(src/'src/device.rs',[
        ('    let digest;','    eprintln!("draw {first} {vectors} {} {count}",data.len());\n    let digest;',1),
        ('        g.verify(root, q, &binding, &proof)?;', '''        eprintln!("frame {} {} {}", i, q.point.len(), proof.len());
        static SESSIONS: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());
        let mut prior = SESSIONS.lock().unwrap();
        assert_eq!(binding.len(), 32);
        assert!(!prior.contains(&binding));
        prior.push(binding.clone());
        drop(prior);
        g.verify(root, q, &binding, &proof)?;
        eprintln!("done");''',1)])
    env=dict(os.environ,CARGO_TARGET_DIR=str(work/'target'),CARGO_BUILD_JOBS='2',RAYON_NUM_THREADS='3')
    with (work/'build.log').open('w') as log:
        sp.run(['cargo','+1.99.1','build','--locked','--offline','--release','--bin','qwen3-proof'],
             env=env,cwd=src,stdout=log,stderr=sp.STDOUT,check=True)
exe=work/'target/release/qwen3-proof'
if not exe.exists():build()
def rows(file):
    with file.open() as f:return list(csv.DictReader(f))
def dump(file,data):
    with (dest/file).open('w') as f:
        w=csv.DictWriter(f,data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def parse(k,log):
    cur=None
    lane=0
    state=None
    for line in log.splitlines():
        tag,*v=line.split()
        if tag=='draw':
            assert cur is None
            first,vec,data,count=v
            if first=='true':
                lane+=1
                draws.append(dict(case=k,lane=lane,vectors=vec,lead=int(data),main=0,bulk=0,fields=0))
            d=draws[-1]
            d['main']+=1
            d['bulk']+=(int(count)+7)//8 if int(count)>6 else 0
            d['fields']+=int(count)
        elif tag=='frame':
            assert cur is None
            i,n,b=map(int,v)
            cur=dict(case=k,lane=lane,group=i,variables=n,frame_B=b,absorbs=0,absorb_B=0,
                     squeezes=0,squeeze_B=0,streams=0,turns=0)
            a=s=p=0
            fresh=True
            first=len(groups)
            gates=[]
            state='ready'
        elif tag=='work':
            assert state=='ready' and cur is not None
            kind,bits,nonce,*site=v
            site=' '.join(site)
            assert catalog[n][len(gates)]==(kind,int(bits),int(nonce),site)
            gates.append(int(bits))
            state='nonce'
        elif tag=='passed':
            assert state=='checked'
            state='challenge'
        elif tag=='duplex':
            mode,w,r,m=v
            assert (w,r)==('200','136') and cur is not None,(k,tag,v)
            m=int(m)
            if mode=='A':
                if state=='nonce':
                    assert m==8
                    state='word'
                else:assert state=='ready'
                cur['absorbs']+=1
                cur['absorb_B']+=m
                s=0
                fresh=True
                p+=(a+m-1)//136
                a=(a+m-1)%136+1
            elif mode=='S':
                if state=='word':
                    assert fresh and m==8
                    state='checked'
                else:
                    assert state=='challenge' and not fresh and m>0
                    state='ready'
                cur['squeezes']+=1
                cur['squeeze_B']+=m
                if fresh:
                    groups.append(dict(case=k,lane=lane,group=i,variables=n,stream=cur['streams'],
                                       sizes=str(m)))
                    cur['streams']+=1
                    fresh=False
                else:groups[-1]['sizes']+=' '+str(m)
                a=0
                p+=(s+m+135)//136-(s+135)//136
                s+=m
            else:
                assert mode=='P' and m==1
                cur['turns']+=1
        elif tag=='done':
            assert cur and p==cur['turns'] and len(groups)-first==cur['streams'],(k,p,cur)
            assert state=='ready' and len(gates)==len(catalog[n])==cur['streams']
            typed.append(dict(case=k,lane=lane,group=i,variables=n,work=len(gates),
                              heavy=sum(g>=2 for g in gates),bits=sum(gates),
                              order_sha256=sha_order(catalog[n])))
            frames.append(cur)
            cur=None
        else:raise ValueError(line[:64])
    assert lane==(1 if k in ['basefresh','vfresh'] else 2)
    assert cur is None
dest.mkdir(exist_ok=True,parents=True)
frames=[];draws=[];groups=[];typed=[]
catalog={}
for r in rows(report.parent/'native.csv'):
    if int(r['grind']):
        catalog.setdefault(int(r['vars']),[]).append(
            (r['kind'],int(r['grind']),int(r['nonce']),r['site']))
def sha_order(plan):
    return hashlib.sha256(json.dumps(plan,separators=(',',':')).encode()).hexdigest()
inputs={r['name']:r['input'] for r in json.loads(plan.read_bytes()) if r['control']=='run66'}
files={sha(f):f for f in raw.glob('*.proof')}
for rec in rows(report/'verified.csv'):
    key=rec['case']
    name='fresh' if key in ['basefresh','vfresh'] else key
    mode={'basefresh':'','vfresh':'-vectors'}.get(key,'-pair')
    args=[exe,'verify'+mode,reg,rec['pin'],inputs[name],files[rec['digest']]]
    a=sp.run(args,capture_output=True,text=True,env=dict(os.environ,RAYON_NUM_THREADS='3'),timeout=120)
    (work/(key+'.log')).write_text(a.stderr)
    assert a.returncode==0,(key,a.stderr[-160:])
    data=json.loads(a.stdout)
    assert data['packet_bytes']==int(rec['bytes'])
    pred=b''.join(x.to_bytes(4,'little') for x in data['report']['predictions'])
    assert hashlib.sha256(pred).hexdigest()==rec['predictions_sha256']
    parse(key,a.stderr)
    print(key,len(draws),len(frames),flush=True)
assert len(draws)==34 and len(frames)==102
dump('moves.csv',draws)
dump('duplex.csv',frames)
runs={}
for z in groups:
    k=z['variables'],z['stream']
    if k in runs:assert runs[k]==z['sizes']
    runs[k]=z['sizes']
dump('streams.csv',[dict(variables=n,stream=i,sizes=v) for (n,i),v in sorted(runs.items())])
dump('gates.csv',typed)
