"""Run after building flashprove-qa. Arguments: Akita checkout and Cargo target/release/deps."""
import json, os, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
P=pathlib.Path
root,deps=map(lambda x:P(x).resolve(),sys.argv[1:])
here=P(__file__).resolve().parent
def extern(names):
    args=[]
    for name in names.split():
        paths=list(deps.glob(f'lib{name}-*.rlib'))
        if len(paths)>1:
            def normal(path):
                suffix=path.stem.split('-')[-1]
                info=deps.parent/'.fingerprint'/f'{name.replace("_","-")}-{suffix}'/f'lib-{name}.json'
                return 'cuda-sumcheck-no-pow' not in json.loads(info.read_text())['features']
            paths=list(filter(normal,paths))
        path,=paths
        args.extend(['--extern',f'{name}={path}'])
    return args
cases=[(2048,128),(2048,64),(2048,32),(2048,16),(1024,32),(512,64)]
with tempfile.TemporaryDirectory() as td:
    tmp=P(td)
    shutil.copytree(root/'crates/akita-planner/src',tmp/'src')
    f=tmp/'src/planner/root_layouts.rs'
    text=f.read_text()
    marker='        split_domain.sort_unstable_by'
    assert text.count(marker)==1
    # Only fix the root geometry. Suffix search, SIS checks and the validator are unchanged.
    f.write_text(text.replace(marker,'''        let d:usize=std::env::var("QA_D").unwrap().parse().unwrap();
        let p:usize=std::env::var("QA_P").unwrap().parse().unwrap();
        split_domain.clear();
        if dimensions.d_a()==d {
            split_domain.push(reduced_vars - p.ilog2() as usize);
        }
'''+marker))
    cmd=['rustc','--edition=2021','-O','-L',f'dependency={deps}']
    lib=tmp/'libqa_planner.rlib'
    subprocess.run(cmd+['--crate-name','qa_planner','--crate-type=rlib','--cfg','feature="transcript-keccak"',tmp/'src/lib.rs','-o',lib]+extern('akita_error akita_challenges akita_params akita_schedules libm'),check=True)
    subprocess.run(cmd+[here/'qa-layout.rs','--extern',f'qa_planner={lib}','-o',tmp/'sweep']+extern('akita_config akita_params akita_schedules'),check=True)
    def run(pair):
        d,p=pair
        r=subprocess.run([tmp/'sweep'],env=dict(os.environ,QA_D=str(d),QA_P=str(p)),capture_output=True,text=True)
        if r.returncode:
            raise RuntimeError((pair,r.stderr))
        assert r.stdout.startswith(f'{d},{p},')
        print(r.stdout,flush=True,end='')
        return r.stdout
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,cases))
    (here.parent/'results/qa-layout.csv').write_text('D,P,blocks_per_poly,low_column_rounds,physical_width,partial_base_elements,inner_digits,inner_rank,outer_rank,root_output_coefficients,recursive_folds,setup_elements,estimated_pcs_payload_bytes,root_direct_bytes,offloaded_edges\n'+''.join(rows))
