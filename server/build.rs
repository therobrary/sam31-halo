use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = env::var("HALO_KERNELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.parent().unwrap().join("kernels"));
    let rocm_lib = env::var("HALO_ROCM_LIB")
        .unwrap_or_else(|_| "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib".to_string());

    println!("cargo:rerun-if-changed={}", kernels_dir.join("libhalo_sam.a").display());
    println!("cargo:rustc-link-search=native={}", kernels_dir.display());
    println!("cargo:rustc-link-search=native={}", rocm_lib);
    println!("cargo:rustc-link-lib=static=halo_sam");
    println!("cargo:rustc-link-lib=dylib=hipblaslt");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
