use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=worker.rs");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    println!("cargo:rerun-if-changed=../search/src");
    println!("cargo:rerun-if-changed=../search/Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.lock");

    // Separate target directory avoids contending with the parent Cargo lock.
    // The search crate has no dependency on this crate or its build script.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let status = Command::new(env::var_os("CARGO").unwrap())
        .args([
            "build",
            "--locked",
            "--release",
            "--bin",
            "r-runtime-search",
            "--target",
            &target,
            "--target-dir",
        ])
        .arg(out.join("search"))
        .current_dir("../search")
        .env("CARGO_PROFILE_RELEASE_OPT_LEVEL", "s")
        .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
        .status()
        .unwrap();
    assert!(status.success(), "building search worker");
    std::fs::copy(
        out.join("search")
            .join(target)
            .join("release/r-runtime-search"),
        out.join("search-worker"),
    )
    .unwrap();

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
