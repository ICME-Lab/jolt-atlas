"""Trace the joint native Q4 verifier on the five published examples, in a scratch copy."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from tape import root, demo, pin, split, Tape

if not __debug__:
    raise RuntimeError("checks disabled")
app = root.parent/"qwen3-proof"
catalog = app/"native/joint.catalog"
spg, dest = (Path(p).resolve() for p in sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
env = dict(os.environ,CARGO_BUILD_JOBS="2",RAYON_NUM_THREADS="3")
target = Path(env.get("CARGO_TARGET_DIR",root/"target")).resolve()
env["CARGO_TARGET_DIR"]=str(target)
def edit(file,*pairs):
    s=file.read_text()
    for a,b,n in pairs:
        assert s.count(a)==n,(file,a)
        s=s.replace(a,b)
    file.write_text(s)

def build(tmp):
    subprocess.run([root/"demo.sh","build"],env=env,check=True)
    a,b,v=tmp/"qwen3-proof",tmp/"reader",tmp/"spongefish"
    shutil.copytree(spg,v)
    shutil.copytree(app/"build/akita",a/"build/akita")
    shutil.copytree(app/"native",a/"native")
    shutil.copytree(root/"src",b/"src")
    (b/"src/bin/reader.rs").rename(b/"src/bin/stream38.rs")
    for f in ["Cargo.toml","Cargo.lock"]:
        shutil.copy(root/f,b/f)
    stanza='name = "spongefish"\nversion = "0.8.0"\n'
    old=stanza+'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "62560b5029264a655fc461a0ecadc4d24862799190897d3225b3272b7a3f13b7"\n'
    edit(b/"Cargo.lock",(old,stanza,1))
    with (b/"Cargo.toml").open("a") as f:
        f.write('\n[patch.crates-io]\nspongefish = { path = "../spongefish" }\n')
    # Read the same plan as the verifier just before it binds the instance.
    crates=a/"build/akita/crates"
    plan="            akita_transcript::bind_instance(state, &descriptor_bytes)?;"
    edit(crates/"akita-verifier/src/fold/verify.rs",(plan,'''
            for r in grinding_plan.runs() {
                eprintln!("plan {} {} {} {} {} {:?} {:?}", r.grind_bits(), r.nonce_bits(),
                   r.loss_factor(), r.multiplicity(), r.challenge_set_bits(), r.kind(), r.site());
            }
'''+plan,1))
    nonce='        verifier_context(state, nonce_record);'
    check='        verifier_context(state, check_record);'
    edit(crates/"akita-types/src/transcript_grinding/replay.rs",
         (nonce,nonce+'\n        eprintln!("work {bits} {} {kind:?} {site:?}",entry.nonce_bits);',1),
         (check,'        eprintln!("pass");\n'+check,1))
    open_frame='        joint.verify(groups, &binding, self.bytes(n)?)'
    edit(b/"src/wire.rs",(open_frame,'''
        eprintln!("start {} {} {}", n, self.off, binding.iter().map(|b|format!("{b:02x}")).collect::<String>());
        for (r,q) in &groups {
            eprintln!("group {} {} {}", r.len(), q.point.len(), q.values.len());
        }
        joint.verify(groups, &binding, self.bytes(n)?)?;
        eprintln!("end");
        Ok(())''',1))
    turn='self.permutation.permute_mut(&mut self.permutation_state);'
    src=v/"src/duplex_sponge.rs"
    edit(src,('        self.squeeze_pos = RATE;','        self.squeeze_pos = RATE;\n        trace("a", WIDTH, RATE, input.len());',1),
             ('\n        self.absorb_pos = 0;','\n        self.absorb_pos = 0;\n        trace("s", WIDTH, RATE, output.len());',1),
             (turn,'trace("p", WIDTH, RATE, 1); '+turn,2))
    with src.open('a') as f:
        f.write('''
fn trace(tag: &str, w: usize, r: usize, len: usize) {
    extern crate std;
    std::eprintln!("sponge {tag} {w} {r} {len}");
}
''')
    subprocess.run(["cargo","+1.99.1","build","--locked","--offline","--release",
        "--manifest-path",b/"Cargo.toml","--bin","stream38"],env=env,check=True)
    return target/"release/reader",target/"release/stream38"

def parse(lines,name,index,source,req):
    header,size,off,binding=next(lines).split()
    assert header=="start" and int(size)+int(off)==len(source)
    tape=Tape(req,source,index)
    info,_=tape.run()
    assert int(size)==info["native"] and len(bytes.fromhex(binding))==32
    assert hashlib.sha3_256(tape.chain+bytes.fromhex(binding)).hexdigest()==info["last_event_sha3_256"]
    groups=[list(map(int,next(lines).split()[1:])) for _ in range(3)]
    assert [g[1:] for g in groups]==[[26,1],[30,1],[32,1]]
    stage="idle"
    expected=[]
    runs=[]
    count=Counter()
    i=a=s=turns=0
    for line in lines:
        tag,*v=line.split()
        if tag=="plan":
            assert stage=="idle" and not i
            bits,nonce,loss,mult,cb=map(int,v[:5])
            record=dict(bits=bits,width=nonce,loss=loss,multiplicity=mult,challenge_set_bits=cb,
                        kind=v[5],site=" ".join(v[6:]),squeeze="")
            runs.append(record)
            if bits:
                assert mult==1
                record["outputs"]=int(record["kind"]!="FoldChallengeWork")
                expected.append(record)
            elif record["kind"]=="FoldChallengeGroup":
                assert expected[-1]["kind"]=="FoldChallengeWork"
                expected[-1]["outputs"]+=1
            else:
                assert record["kind"]=="FoldResponse"
        elif tag=="work":
            assert stage=="idle" and i<len(expected)
            x=expected[i]
            assert (int(v[0]),int(v[1]),v[2]," ".join(v[3:]))==(x["bits"],x["width"],x["kind"],x["site"])
            stage="nonce"
            sizes=[]
        elif tag=="pass":
            assert stage=="checked"
            stage="challenge"
        elif tag=="sponge":
            mode,w,r,n=v
            assert (w,r)==("200","136")
            n=int(n)
            count[mode]+=1
            if mode=="a":
                assert stage in ["idle","nonce"]
                if stage=="nonce":
                    assert n==8
                    stage="word"
                count["absorbed"]+=n
                turns+=(a+n-1)//136
                a=(a+n-1)%136+1
                s=0
            elif mode=="s":
                if stage=="word":
                    assert n==8 and s==0
                    stage="checked"
                else:
                    assert stage=="challenge" and s==8+sum(sizes) and n>0
                    sizes.append(n)
                    if len(sizes)==x["outputs"]:
                        x["squeeze"]=" ".join(map(str,sizes))
                        stage="idle"
                        i+=1
                count["squeezed"]+=n
                turns+=(s+n+135)//136-(s+135)//136
                a=0
                s+=n
            else:
                assert mode=="p" and n==1
        else:
            assert tag=="end" and stage=="idle" and i==len(expected) and i>0
            assert count["s"]==i+sum(x["outputs"] for x in expected) and count["p"]==turns
            return (groups,runs),dict(name=name,index=index,binding=binding,frame=int(size),
                work=i,absorbs=count["a"],absorbed=count["absorbed"],squeezes=count["s"],
                squeezed=count["squeezed"],permutations=turns)
    raise RuntimeError("unterminated frame")

def main():
    j=json.loads(catalog.read_bytes())
    row,=j["rows"]
    s=row["schedule"]
    widths=[s["root"]["input_witness_len"]]
    for step in [s["root"],*s["recursive_folds"]]:
        assert widths[-1]==step["input_witness_len"]
        widths.append(step["output_witness_len"])
    assert widths[-1]==s["terminal"]["input_witness_len"]
    entries=s["root"]["params"]["groups"]["entries"]
    meta=dict(pin=pin.hex(),catalog=sha(catalog),epoch=j["protocol_epoch"],family=j["family_name"],
        arities=[d["profile"]["group"] for d in entries],lengths=widths)
    frames=[]
    same=None
    with tempfile.TemporaryDirectory() as d:
        plain,logged=build(Path(d))
        for name in ["history","sum","space","sample","history-pair"]:
            pair=name.endswith("-pair")
            request=demo/(name.split("-")[0]+".json")
            proof=demo/(name+".proof")
            args=["report"+("-pair" if pair else ""),demo/"device.reg",request,proof]
            def ask(exe):
                p=subprocess.run([exe,*args],env=env,capture_output=True,text=True)
                assert p.returncode==0,p.stderr[-900:]
                return p
            out=ask(logged)
            assert out.stdout==ask(plain).stdout and json.loads(out.stdout)["generated"]
            lines=iter(l for l in out.stderr.splitlines() if not l.startswith(("registration_ms ","verified ")))
            for index,src in enumerate(split(proof.read_bytes(),pair)):
                current,frame=parse(lines,name,index,src,json.loads(request.read_bytes()))
                if same is None:
                    same=current
                assert current==same
                frames.append(frame)
            assert next(lines,None) is None
    groups,plan=same
    meta["root_bytes"]=[x[0] for x in groups]
    assert frames[0]["binding"]==frames[-2]["binding"] and len({x["binding"] for x in frames})==5
    meta["frames"]=frames
    meta["all_entries"]=sum(x["multiplicity"] for x in plan)
    meta["work_bits"]=dict(sorted(Counter({b:sum(x["multiplicity"] for x in plan if x["bits"]==b)
        for b in {x["bits"] for x in plan}}).items()))
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"joint.csv").open("w") as f:
        w=csv.DictWriter(f,plan[0],lineterminator="\n")
        w.writeheader()
        w.writerows(plan)
    meta["schedule"]=sha(dest/"joint.csv")
    print(json.dumps(meta,indent=2))

if __name__=="__main__":
    main()
