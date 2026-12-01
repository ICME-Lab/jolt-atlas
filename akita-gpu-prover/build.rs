use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/metal.m");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let archive = out.join("libakita_metal.a");
    let object = out.join("metal.o");
    assert!(Command::new("xcrun")
        .args(["clang", "-fobjc-arc", "-Os", "-c", "src/metal.m", "-o"])
        .arg(&object)
        .status()
        .expect("invoke clang")
        .success());
    assert!(Command::new("xcrun")
        .args(["libtool", "-static", "-o"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("invoke libtool")
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=akita_metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
}
