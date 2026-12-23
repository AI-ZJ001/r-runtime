use std::{env, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=worker.rs");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    // Embed the standalone worker in the extension so wheels need no companion install.
    let mut rustc = Command::new(env::var_os("RUSTC").unwrap());
    rustc
        .args([
            "worker.rs",
            "--edition=2024",
            "-Copt-level=s",
            "-Cstrip=symbols",
            "--target",
        ])
        .arg(env::var_os("TARGET").unwrap())
        .arg("--out-dir")
        .arg(env::var_os("OUT_DIR").unwrap());
    if let Some(linker) = env::var_os("RUSTC_LINKER") {
        rustc
            .arg("-C")
            .arg(format!("linker={}", linker.to_string_lossy()));
    }
    assert!(rustc.status().unwrap().success(), "building sandbox worker");
}
