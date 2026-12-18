"""Package an isolated device run. See the native-worker preamble in qwen3-device."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

here = Path(__file__).resolve().parent
app = here.parents[3]/"qwen3-4b-proof"
base = app.parent/"qwen3-proof"
cuda = app/"build/cuda"
work, dest, data = map(Path,sys.argv[1:4])
dest.mkdir(exist_ok=True)
files = {p.name:p.read_bytes() for p in sorted(cuda.glob('*.cu*'))
         if p.suffix in ('.cu','.cuh') and '-check' not in p.name}
files["Makefile"] = (cuda/"Makefile").read_bytes()
for name in ["joint.header","joint.layout"]:
    files[name] = (work/"joint"/name).read_bytes()
for p in sorted((app/"device").glob("*.cu*")):
    files["app/"+p.name] = p.read_bytes()
for n in [32,30,26]:
    for suffix in ['setup','layout']:
        name = f"{n}.{suffix}"
        b = ((work/"joint")/name).read_bytes()
        if suffix=='setup' and (n!=32 or len(sys.argv)<5):
            name+='.sha'
            b = hashlib.sha256(b).hexdigest().encode()
        files[name] = b
files["register.py"] = (app/"register.py").read_bytes()
files["device.reg"] = (work/"large/device.reg").read_bytes()
assert hashlib.sha256(files["device.reg"]).hexdigest()==(work/"large/pin").read_text().strip()
preamble = (here.parent/'qwen3-device/h100.py').read_text().split("if (root/'bench.json').is_file():")[0]
files['h100.py'] = (preamble+(here/'worker.py.in').read_text()).encode()
if data.suffix==".json":
    batch=json.loads(data.read_bytes())
    if any(r.get("scalar") for r in batch):
        from gpu_trial import apply
        apply(files,"scalar-leaf.patch")
        files["h100.py"]=files["h100.py"].replace(b"'global']",b"'global','scan','fused']")
    if any(r.get("ahead") or r.get("pairfold") or r.get("grid32") for r in batch):
        from gpu_trial import apply
        apply(files,"lookahead.patch")
        files["h100.py"]=files["h100.py"].replace(b"'scan','fused']",b"'scan','fused','ahead','pairfold','grid32']")
    if any(r.get("scalars") or r.get("ratios") or r.get("firsts") or r.get("ends") for r in batch):
        from gpu_trial import apply
        apply(files,"weighted-lanes.patch")
        files["h100.py"]=files["h100.py"].replace(b"'-lcublas'",b"'-lcublas','-Xptxas=-v'")
        files["h100.py"]=files["h100.py"].replace(b"'pairfold','grid32']",b"'pairfold','grid32','scalars','ratios','firsts','ends']")
    if any(r.get("credit") or r.get("packed48") or r.get("onlygate") or r.get("onlygap") or r.get("limbdot") or r.get("rowdot") for r in batch):
        from gpu_trial import apply
        apply(files,"credit.patch")
        files["h100.py"]=files["h100.py"].replace(b"'firsts','ends']",b"'firsts','ends','credit','packed48','onlygate','onlygap','limbdot','rowdot']")
    if any(r.get("q8") or r.get("ff8") for r in batch):
        from gpu_trial import apply
        apply(files,"byte-gemm.patch")
        files["h100.py"]=files["h100.py"].replace(b"'global']",b"'global','q8','ff8','compare','prepack']")
    elif any(r.get("gap17") or r.get("panel") or r.get("stripe") for r in batch):
        from gpu_trial import apply
        apply(files,"panel.patch")
        files["h100.py"]=files["h100.py"].replace(b"'global']",b"'global','tile','reuse','stripe','gap17','panel']")
    elif any(r.get("tile") or r.get("reuse") for r in batch):
        from gpu_trial import apply
        apply(files,"block-weights.patch")
        files["h100.py"]=files["h100.py"].replace(b"'global']",b"'global','tile','reuse']")
    if any(r.get("add") or r.get("cross") for r in batch):
        from gpu_trial import apply
        apply(files,"carry.patch")
        files["app/carry.cuh"]=(here/"carry.cuh").read_bytes()
        files["h100.py"]=files["h100.py"].replace(b"'global'",b"'global','add','cross','dot'")
    if any(r.get("ptr") for r in batch):
        from gpu_trial import apply
        apply(files,"endpoint.patch")
        files["h100.py"]=(files["h100.py"].replace(b"'global'",b"'global','ptr'")
                          .replace(b"'-lcublas'",b"'-lcublas','-Xptxas=-v'"))
    if any(r.get("priced") for r in batch):
        from gpu_trial import apply
        apply(files,"priced.patch")
    if any(r.get("hist22") for r in batch):
        from gpu_trial import apply
        apply(files,"hist22.patch")
    if any(r.get("resident") for r in batch):
        from gpu_trial import apply
        apply(files,"resident.patch")
        files["h100.py"]=files["h100.py"].replace(b"'prepack']",b"'prepack','waves']")
    if any(r.get("shift_test") for r in batch):
        from gpu_trial import apply
        apply(files,"shift-test.patch")
        files["h100.py"]=files["h100.py"].replace(b"'waves']",b"'waves','queue','warp','half','row','guess']")
    if any(r.get("causal") for r in batch):
        from gpu_trial import apply
        apply(files,"cut-queue.patch" if batch[0].get("cut") else "queue.patch")
    if any(r.get("native") or r.get("npack") or r.get("nsplit") or r.get("nfold") for r in batch):
        from gpu_trial import signed_trial
        signed_trial(files)
    if any(r.get("diagnose") for r in batch):
        from diagnose import diagnose
        diagnose(files)
    if any(r.get("detail") for r in batch):
        from detail import instrument
        instrument(files)
    if any(a.get("limbs") or a.get("fold59") for a in batch):
        from trial import experiments
        experiments(files,batch)
    for row in batch:
        for name in row['inputs']:
            files[name+'.ids']=(work/(name+'.ids')).read_bytes()
    files['proofs.json']=data.read_bytes()
    if batch[0].get("rank"):
        from gpu_trial import apply
        apply(files,"rank.patch")
        for name in ("rank.cuh","rank_sweep.cuh"):
            files["app/"+name]=(here/name).read_bytes()
        if any(a.get("arith",0)&64 for a in batch):
            from phase_detail import instrument
            instrument(files)
        apply(files,"twist.patch",native=True)
        files["signed_twist.cuh"]=(here/"signed_twist.cuh").read_bytes()
        files["h100.py"]=files["h100.py"].split(b"target='author' if proofs")[0]+(here/"ranks.py.in").read_bytes()
    if batch[0].get("short_grid"):
        from gpu_trial import apply
        apply(files,"range-grid.patch")
        import subprocess
        files['fp64.trial']=subprocess.check_output(["patch","-s","-f","-o","-",
            str(cuda/"fp64.cuh"),str(here/"columns.patch")])
        files["h100.py"]=files["h100.py"].split(b"target='author' if proofs")[0]+(here/"arithmetic.py.in").read_bytes()
    if batch[0].get('paired_scatter'):
        from long_setup import configure
        tmp=files.copy()
        configure(tmp)
        for name in ['phase.dat','mass.dat']:files[name]=tmp[name]
        files['paired/row_shift.cuh']=(here/'support.cuh').read_bytes().split(b'PLANE=T*4096;')[1].split(b'using Counter=')[0]
        for name in ['paired.cu','keep_panel.cuh','causal_shift.cuh','paired_proof.cuh','odd_sites.cuh']:
            files['paired/'+name]=(here/name).read_bytes()
        files['h100.py']+=b"""
assert run('paircompile',[nvcc,'-arch=sm_90','-std=c++17','-O3','--expt-relaxed-constexpr',
    '-Iapp','-I.','paired/paired.cu',lib,'-lcublas','-l:libcrypto.so.3','-o','long'])
assert run('paired',['./long',source,out])
"""
    if batch[0].get("rank"):
        files['h100.py']+=b"\nassert not failed and all(status.values())\n"
    if batch[0].get('support'):
        from long_setup import configure
        tmp=files.copy()
        configure(tmp)
        for name in ['phase.dat','mass.dat']:files[name]=tmp[name]
        files["app/support.cuh"]=(here/"support.cuh").read_bytes()
        files["app/main.cu"]=files["app/main.cu"].replace(b'int main(int argc,char** argv) try {',b'#include "support.cuh"\nint main(int argc,char** argv) try {\n    if(argc==3)return q4::support(argc,argv);')
        files['h100.py']+=b'\nassert run("support",["./author",source,out])\n'
    if batch[0].get('long'):
        from long_setup import configure
        configure(files)
        if batch[0].get('prune'):
            files['app/main.cu']=(here/'timed_panels.cu').read_bytes()
            for name in ['fast_shift.cuh','panel_shift.cuh']:
                files['app/'+name]=(here/name).read_bytes()
            files['h100.py']=files['h100.py'].replace(b"'-lcublas'",b"'-lcublas','-Xptxas=-v'")
        if batch[0].get('causal'):
            files['app/main.cu']=(here/'causal.cu').read_bytes()
            for name in ['keep_panel.cuh','causal_shift.cuh','slab_proof.cuh']:
                files['app/'+name]=(here/name).read_bytes()
            if batch[0].get('cut'):
                files['app/slab_proof.cuh']=(here/'cut_proof.cuh').read_bytes()
elif data.is_dir():
    from tokenizers import Tokenizer
    import numpy as np
    cases = []
    for path in sorted((data/"single-ffn").glob("headend4-*.npz")):
        ids = np.load(path)['ids']
        assert len(ids)==1024
        cases.append([path.stem.split('-')[-1],len(ids),0,*ids])
    assert len(cases)==8
    tokenizer = Tokenizer.from_file(str(data/"four/tokenizer.json"))
    for label,n,prompt in [
        ("history",1024,"Write a history of the development of mathematics in 2000 words."),
        ("space",1024,"List one hundred interesting space facts, with explanations for each fact and practical examples."),
        ("sum",40,"What is 19 + 23? Answer briefly.")]:
        ids = tokenizer.encode("<|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n").ids
        if n==1024: assert len(ids)==24
        cases.append([label,len(ids),n,*ids])
    files["cases.txt"] = "".join(" ".join(map(str,r))+"\n" for r in cases).encode()
else:
    files["cases.txt"] = data.read_bytes()
checks = ""
with tarfile.open(dest/"bundle.tar","w:xz",preset=0) as out:
    def add(name,b):
        item = tarfile.TarInfo(name)
        item.mode = 0o600
        item.size = len(b)
        out.addfile(item,io.BytesIO(b))
    for name,b in sorted(files.items()):
        assert b
        if name.endswith(".py"):compile(b,name,"exec")
        checks+=hashlib.sha256(b).hexdigest()+"  "+name+"\n"
        add(name,b)
    (dest/"inputs.sha256").write_text(checks)
    add("inputs.sha256",checks.encode())
print((dest/"bundle.tar").stat().st_size)
