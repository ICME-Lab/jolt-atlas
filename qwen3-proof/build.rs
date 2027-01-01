use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=cuda/author.cu");
    println!("cargo:rerun-if-env-changed=Q3_CUDA_CLANG");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("author.ptx");
    let mut cmd = if let Some(cc) = env::var_os("Q3_CUDA_CLANG") {
        let mut c = Command::new(cc);
        c.args([
            "--cuda-device-only",
            "-x",
            "cuda",
            "--cuda-gpu-arch=sm_90",
            "-nocudainc",
            "-nocudalib",
            "-S",
            "-Wall",
            "-Werror",
        ]);
        c
    } else {
        let mut c = Command::new("nvcc");
        c.args(["--ptx", "-arch=compute_90"]);
        c
    };
    let ok = cmd
        .args(["-O3", "-std=c++17", "cuda/author.cu", "-o"])
        .arg(&out)
        .status()
        .expect("use nvcc or set Q3_CUDA_CLANG to an LLVM clang++ with NVPTX support");
    assert!(ok.success(), "building CUDA kernels");
    let mut data = fs::read(&out).unwrap();
    data.push(0);
    fs::write(out, data).unwrap();
}
