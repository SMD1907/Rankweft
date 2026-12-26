use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=dispatch.cpp");
    println!("cargo:rerun-if-changed=resident.cpp");
    println!("cargo:rerun-if-changed=short_layout.hpp");
    println!("cargo:rerun-if-env-changed=RYZEN_AI_INSTALLATION_PATH");
    println!("cargo:rerun-if-env-changed=XILINX_XRT");
    if env::var_os("CARGO_FEATURE_AMD").is_none() {
        return;
    }
    let sdk = env::var_os("RYZEN_AI_INSTALLATION_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env::var_os("HOME").unwrap()).join("opt/ryzenai-venv"));
    let site = Command::new(sdk.join("bin/python"))
        .args([
            "-c",
            "import sysconfig;print(sysconfig.get_path('platlib'))",
        ])
        .output()
        .expect("AMD SDK Python");
    assert!(
        site.status.success(),
        "Could not locate AMD SDK site-packages"
    );
    let site = PathBuf::from(String::from_utf8(site.stdout).unwrap().trim());
    let xrt = PathBuf::from(env::var_os("XILINX_XRT").unwrap_or_else(|| "/opt/xilinx/xrt".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut archive = Command::new("ar");
    archive.arg("rcs").arg(out.join("libdispatch.a"));
    for source in ["dispatch.cpp", "resident.cpp"] {
        let obj = out.join(source).with_extension("o");
        assert!(
            Command::new("g++")
                .args(["-std=c++20", "-O2", "-fPIC", "-Wall", "-Wextra", "-isystem"])
                .arg(site.join("ryzenai_dynamic_dispatch/include/ryzenai/dynamic_dispatch"))
                .arg("-isystem")
                .arg(xrt.join("include"))
                .args(["-c", source, "-o"])
                .arg(&obj)
                .status()
                .unwrap()
                .success(),
            "Failed to compile {source}"
        );
        archive.arg(obj);
    }
    assert!(archive.status().unwrap().success());
    for path in [out, site.join("voe/lib"), xrt.join("lib")] {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
    for lib in [
        "static=dispatch",
        "dylib=dyn_dispatch_core",
        "dylib=xrt_coreutil",
        "dylib=stdc++",
    ] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
