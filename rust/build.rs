use std::path::PathBuf;
use std::process::Command;

fn detect_cann_home() -> Option<String> {
    for var in ["ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"] {
        if let Ok(p) = std::env::var(var) {
            if !p.is_empty() && PathBuf::from(&p).join("aarch64-linux").exists() {
                return Some(p);
            }
        }
    }
    for candidate in [
        "/usr/local/Ascend/cann-9.3.0",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
        "/data/cann/cann-9.3.0.P257",
    ] {
        if PathBuf::from(candidate).join("aarch64-linux").exists() {
            return Some(candidate.to_string());
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap_or(&manifest_dir).to_path_buf();
    let arch = std::env::var("OMINIX_AIV_ARCH").unwrap_or_else(|_| "dav-c220-vec".to_string());
    let prebuilt_elf = repo_root
        .join("prebuilt")
        .join(&arch)
        .join("ominix_aiv_kernels.elf");
    let build_script = repo_root.join("scripts/build_elf.sh");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let out_elf = out_dir.join("ominix_aiv_kernels.elf");

    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
    println!("cargo:rerun-if-env-changed=OMINIX_AIV_ARCH");
    println!("cargo:rerun-if-env-changed=OMINIX_AIV_BUILD_FROM_SOURCE");
    println!("cargo:rerun-if-changed={}", prebuilt_elf.display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/ominix_aiv_all.cpp").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/common/ominix_aiv_common.h").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/norm_quant.inl").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/activations.inl").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/common/euler.h").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/routing_reduction.inl").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/mxfp4_ssm.inl").display());
    println!("cargo:rerun-if-changed={}", repo_root.join("kernels/ulysses_sp.inl").display());

    let force_rebuild = std::env::var("OMINIX_AIV_BUILD_FROM_SOURCE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if force_rebuild || !prebuilt_elf.exists() {
        let status = Command::new("bash")
            .arg(&build_script)
            .env("OMINIX_AIV_ARCH", &arch)
            .status()
            .expect("Failed to execute scripts/build_elf.sh to build dav-c220-vec AIV ELF");
        assert!(status.success(), "scripts/build_elf.sh failed");
    }

    std::fs::copy(&prebuilt_elf, &out_elf).unwrap_or_else(|e| {
        panic!(
            "Failed to copy {} -> {}: {e}",
            prebuilt_elf.display(),
            out_elf.display()
        )
    });

    if let Some(cann_home) = detect_cann_home() {
        let cann_lib = format!("{cann_home}/aarch64-linux/lib64");
        let drv_lib = "/usr/local/Ascend/driver/lib64";
        let drv_common = "/usr/local/Ascend/driver/lib64/common";
        let drv_driver = "/usr/local/Ascend/driver/lib64/driver";
        for dir in [&cann_lib, drv_lib, drv_common, drv_driver] {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        }
        println!("cargo:rustc-link-lib=dylib=ascendcl");
    }
}
