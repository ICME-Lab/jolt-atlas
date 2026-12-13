"""Restrict only the root geometry of a temporary Akita planner. Validators are stock."""
import os, pathlib, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
P = pathlib.Path
root, deps = [P(p).resolve() for p in sys.argv[1:]]
here = P(__file__).resolve().parent
def extern(names):
    args = []
    for name in names.split():
        lib, = deps.glob(f'lib{name}-*.rlib')
        args += ['--extern', f'{name}={lib}']
    return args
cases = [(2048,128),(2048,64),(2048,32),(2048,256),(1024,64),(1024,128),(1024,256),(512,128)]
with tempfile.TemporaryDirectory() as td:
    tmp = P(td)
    shutil.copytree(root/'crates/akita-planner/src',tmp/'src')
    f = tmp/'src/planner/root_layouts.rs'
    source = f.read_text()
    marker = '        split_domain.sort_unstable_by'
    assert source.count(marker)==1
    f.write_text(source.replace(marker,'''        let d:usize=std::env::var("WEIGHT_D").unwrap().parse().unwrap();
        let p:usize=std::env::var("WEIGHT_P").unwrap().parse().unwrap();
        split_domain.clear();
        if dimensions.d_a()==d {
            split_domain.push(reduced_vars - p.ilog2() as usize);
        }
'''+marker))
    main=(here/'weight-plan.rs').read_text().replace('[22, 20, 26, 28, 29, 30]','[22]').replace(
        '[1, 4, 8, 16, 32, 64, 112, 128, 144]', '[1, 128]')
    assert '[1, 128]' in main and 'in [22]' in main
    (tmp/'main.rs').write_text(main)
    cmd=['rustc','--edition=2021','-O','-L',f'dependency={deps}']
    lib=tmp/'libakita_planner.rlib'
    subprocess.run(cmd+['--crate-name','akita_planner','--crate-type=rlib','--cfg','feature="transcript-keccak"',tmp/'src/lib.rs','-o',lib]+extern('akita_error akita_challenges akita_params akita_schedules libm'),cwd=root,check=True)
    subprocess.run(cmd+[tmp/'main.rs','--extern',f'akita_planner={lib}','-o',tmp/'sweep']+extern('akita_config akita_params akita_schedules'),cwd=root,check=True)
    def run(pair):
        d,p=pair
        r=subprocess.run([tmp/'sweep'],cwd=root,env=dict(os.environ,WEIGHT_D=str(d),WEIGHT_P=str(p)),capture_output=True,text=True)
        lines=r.stdout.splitlines()
        if r.returncode and 'UnsupportedSchedule' not in r.stderr:
            raise RuntimeError((pair,r.stderr))
        assert lines and all(line.split(',')[2:4]==[str(d),str(p)] for line in lines[1:])
        return lines, r.stderr
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(lines,reason) in enumerate(pool.map(run,cases)):
            if not i: print(lines[0])
            for row in lines[1:]: print(row,flush=True)
            if reason: print(cases[i],reason.strip()[:500],file=sys.stderr,flush=True)
