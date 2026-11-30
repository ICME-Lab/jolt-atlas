# Reproduce the paired native Sumcheck comparison from the repository checkout.
# Temporarily injects a test-only baseline controller; restores all source bytes.
# Run without concurrent edits or Cargo jobs: python3 akita-gpu-prover/tests/support/compare-fusion.py
from pathlib import Path
import subprocess,os
os.chdir(Path(__file__).resolve().parents[3])
root=Path('akita-gpu-prover');paths=[root/'src/lib.rs',root/'tests/device.rs',root/'tests/support/reference.rs'];saved={p:p.read_bytes() for p in paths}
try:
 p=paths[0];s=p.read_text();s=s.replace('    config: DeviceRoundConfig,\n}\nstruct DeviceContract','    config: DeviceRoundConfig,\n    #[cfg(test)]\n    old_reduction: [u32; 2],\n}\nstruct DeviceContract');s=s.replace('                config,\n            });\n            for i in 0..current.len()', '                config,\n                #[cfg(test)]\n                old_reduction: [blocks as u32, degree as u32 + 1],\n            });\n            for i in 0..current.len()')
 needle='''                        batch.encode(
                            "device_round",'''
 assert needle in s;s=s.replace(needle,'''                        #[cfg(test)]
                        if crate::reference::BEFORE_FUSION.get() {
                            crate::reference::old_endpoint(&mut batch, &self.state, work, round)?;
                            continue;
                        }
'''+needle);p.write_text(s)
 p=paths[2];p.write_text(p.read_text()+'''
thread_local! {pub(crate) static BEFORE_FUSION: Cell<bool> = const {Cell::new(false)};}
pub(crate) fn old_gpu(source: &str) -> Result<Gpu> {
    let device=Device::system_default()?;let mut spec=LibrarySpec::new();
    for (name,text) in FIELD_HEADERS {spec=spec.source(name,text);}
    spec=spec.source("before-fusion.metal",source);
    for &name in KERNELS.iter().filter(|&&n|n!="device_round") {spec=spec.kernel(name);}
    for name in ["device_prepare","device_grind","device_finish"] {spec=spec.kernel(name);}
    let library=ShaderLibrary::compile(&device,&spec)?;
    Ok(Gpu {device,library,identity:Rc::new(Identity),metrics:Cell::new(GpuMetrics::default())})
}
pub(crate) fn old_endpoint<'a>(batch:&mut Commands<'a>,state:&'a DeviceBuffer<DeviceSponge>,w:&'a DeviceSumcheck,r:&'a DeviceRound)->Result<()> {
    batch.encode("reduce",&[Binding::buffer(w.partials.as_ref()),Binding::buffer(&w.polynomial),Binding::value(&r.old_reduction)],Grid::linear((w.tail.degree as usize+1)*THREADS,THREADS))?;
    batch.encode("device_prepare",&[Binding::buffer(state),Binding::buffer(&w.polynomial),Binding::buffer(w.output.claim.words.as_ref()),Binding::buffer(&w.messages),Binding::buffer(w.tau.words.as_ref()),Binding::value(&r.config)],Grid::linear(1,1))?;
    batch.encode("device_grind",&[Binding::buffer(state),Binding::buffer(&w.nonces),Binding::value(&r.config)],Grid::linear(THREADS,THREADS))?;
    batch.encode("device_finish",&[Binding::buffer(state),Binding::buffer(&w.polynomial),Binding::buffer(w.output.claim.words.as_ref()),Binding::buffer(&w.nonces),Binding::buffer(w.output.point.words.as_ref()),Binding::value(&r.config)],Grid::linear(1,1))
}
''')
 p=paths[1];p.write_text(p.read_text()+'''
#[test]
#[ignore]
fn measure_paired_before_after() {
    use std::time::Instant;
    let out=std::process::Command::new("git").args(["show","1a7b03d9a:akita-gpu-prover/src/prover.metal"]).output().unwrap();assert!(out.status.success());
    let old=String::from_utf8(out.stdout).unwrap();
    let gpus=[reference::old_gpu(&old).unwrap(),Gpu::new().unwrap()];
    let n=1<<20;
    let digits:Vec<_>=(0..n).map(|i|(i%17) as i8-8).collect();
    let columns:Vec<_>=gpus.iter().map(|g|g.digits(&digits).unwrap()).collect();
    let order=ChallengeFieldOrder::from_field(128,1,(-F::one()).to_canonical_u128()+1).unwrap();
    let mut csv=String::from("degree,loss,trial,path,total_ms,gpu_ms,dispatches,submissions\\n");
    for (degree,loss) in [(2,2),(2,256),(3,3),(4,4),(5,5)] {
        let claim:F=(0..17).map(|i|(0..degree).fold(F::one(),|v,_|v*F::from_i64(i as i64-8))*F::from_u64((n/17+usize::from(i<n%17)) as u64)).sum();
        let inputs:Vec<_>=gpus.iter().map(|g|g.fields(&[claim]).unwrap()).collect();
        let schedule=GrindingPlan::new((0..20).map(|r|GrindingRun::proof_of_work(site(0,r),loss,order).unwrap()).collect(),order).unwrap();
        for trial in 0..9 {
            let mut proofs=Vec::new();
            for offset in 0..2 {
                let i=(trial+offset)%2;reference::BEFORE_FUSION.set(i==0);
                let gpu=&gpus[i];gpu.reset_metrics();let start=Instant::now();
                let mut program=ProofProgram::new(gpu,b"degree-priced",&schedule).unwrap();
                program.sumcheck(vec![columns[i].clone()],vec![Term::new(F::one(),&vec![0;degree]).unwrap()],&inputs[i],site(0,0)).unwrap();
                let proof=program.run().unwrap();let ms=start.elapsed().as_secs_f64()*1000.;let m=gpu.metrics();
                if trial!=0 {csv.push_str(&format!("{degree},{loss},{trial},{},{ms:.6},{:.6},{},{}\\n",if i==0 {"before"}else{"after"},m.gpu_seconds*1000.,m.dispatches,m.submissions));}
                proofs.push(proof);
            }
            assert_eq!(proofs[0],proofs[1]);
        }
    }
    reference::BEFORE_FUSION.set(false);
    std::fs::write("measurements/paired-before-after.csv",csv).unwrap();
}
''')
 env=dict(os.environ,CARGO_BUILD_JOBS='6',CARGO_TARGET_DIR=str(Path('model-specific-proving/target').resolve()))
 with open('/tmp/akita-paired-bench.log','w') as f:
  result=subprocess.run(['cargo','nextest','run','--offline','--manifest-path',str(root/'Cargo.toml'),'--lib','--run-ignored','ignored-only','-E','test(measure_paired_before_after)','--test-threads','1'],env=env,stdout=f,stderr=subprocess.STDOUT)
 print('paired benchmark exit',result.returncode)
finally:
 for p,data in saved.items():p.write_bytes(data)
