use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(target_os = "windows")]
    compile_hlsl_shaders();
}

#[cfg(target_os = "windows")]
fn find_dxc() -> PathBuf {
    if let Ok(explicit) = std::env::var("DXC_PATH") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    if Command::new("dxc.exe").arg("--version").output().is_ok() {
        return PathBuf::from("dxc.exe");
    }

    // Auto-discover latest Windows 10/11 SDK x64 dxc.exe
    let kits_bin = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = std::fs::read_dir(kits_bin) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|s| s.starts_with("10."))
            })
            .collect();
        versions.sort();
        for dir in versions.into_iter().rev() {
            let candidate = dir.join("x64").join("dxc.exe");
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    panic!(
        "Windows SDK dxc.exe not found! Install Windows 10/11 SDK or set DXC_PATH \
         (Radeon VSR compiles HLSL SM 6.2 offline so zero dxcompiler.dll is shipped at runtime)."
    );
}

#[cfg(target_os = "windows")]
fn compile_hlsl_shaders() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let hlsl_dir = manifest_dir
        .parent()
        .expect("workspace root")
        .join("shaders")
        .join("hlsl");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("shaders");
    std::fs::create_dir_all(&out_dir).expect("create OUT_DIR/shaders");

    let dxc = find_dxc();

    let jobs: &[(&str, &str, &str)] = &[
        ("pre_deband_oled.hlsl", "analyze_frame", "pre_analyze_frame.dxil"),
        ("pre_deband_oled.hlsl", "pack_tile_nchw_fp16", "pre_pack_tile.dxil"),
        ("restore_1x_cas.hlsl", "main", "restore_1x_cas.dxil"),
        ("auto_crop_detect.hlsl", "main", "auto_crop_detect.dxil"),
        ("oled_itm_hdr.hlsl", "unpack_tile_to_hdr", "itm_unpack_tile.dxil"),
        ("oled_itm_hdr.hlsl", "apply_1x_to_hdr", "itm_apply_1x.dxil"),
        ("osd_watermark.hlsl", "main", "osd_watermark.dxil"),
    ];

    let mut watched = std::collections::HashSet::new();
    for (file, entry, out_name) in jobs {
        let src = hlsl_dir.join(file);
        if watched.insert(*file) {
            println!("cargo:rerun-if-changed={}", src.display());
        }
        let dst = out_dir.join(out_name);

        let output = Command::new(&dxc)
            .args([
                "-T",
                "cs_6_2",
                "-E",
                entry,
                "-enable-16bit-types",
                "-O3",
                "-WX", // warnings as errors
                "-Fo",
            ])
            .arg(&dst)
            .arg(&src)
            .output()
            .unwrap_or_else(|e| panic!("Failed to invoke dxc.exe ({}): {e}", dxc.display()));

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            panic!(
                "dxc.exe failed compiling {} (entry {}):\n{}\n{}",
                src.display(),
                entry,
                stdout,
                stderr
            );
        }
    }
}
