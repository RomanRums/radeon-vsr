fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    println!("cargo:rerun-if-changed=assets/radeon-vsr.ico");
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_manifest_file("app.manifest");
        res.set_icon("assets/radeon-vsr.ico");
        res.set("ProductName", "Radeon VSR");
        res.set(
            "FileDescription",
            "Radeon VSR - Video Super Resolution & OLED Video HDR",
        );
        res.set("CompanyName", "Radeon VSR Project");
        res.set("InternalName", "radeon-vsr");
        res.set("OriginalFilename", "radeon-vsr.exe");
        res.set("LegalCopyright", "Copyright (c) 2026 Radeon VSR Contributors");

        if let Err(err) = res.compile() {
            panic!("Failed to compile Windows resources (manifest + VersionInfo): {err}");
        }
    }
}
