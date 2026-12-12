use std::{env, fs, path::PathBuf, process::Command};

const SHADERS: &[&str] = &[
    "conv_mix_gate_norm.comp",
    "kv_conv_qknorm.comp",
    "inkling_gqa.comp",
    "moe_router_bucket.comp",
    "moe_nvfp4_mxfp8_gemv.comp",
    "moe_nvfp4_wmma.comp",
    "lm_head_verify.comp",
];

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let shader_dir = PathBuf::from("shaders");

    for name in SHADERS {
        let src = shader_dir.join(name);
        let spv = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());

        let status = Command::new("glslc")
            .args([
                "--target-env=vulkan1.3",
                "--target-spv=spv1.6",
                "-O",
                src.to_str().unwrap(),
                "-o",
                spv.to_str().unwrap(),
            ])
            .status()
            .expect("Failed to execute `glslc` (install shaderc package on Fedora/Arch)");

        assert!(status.success(), "glslc failed compiling {}", src.display());
        assert_eq!(fs::metadata(&spv).unwrap().len() % 4, 0);
    }
}
