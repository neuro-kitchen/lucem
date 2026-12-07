use super::*;

#[test]
fn the_header_declares_ports_numbers_and_output() {
    let h = read_header(&template(Language::Python)).unwrap();
    assert_eq!(h.inputs, vec![ScriptPort { name: "image".into(), port: PortType::Image }]);
    assert_eq!(h.output, PortType::Mask);
    assert_eq!(h.params, vec![ScriptParam { name: "threshold".into(), value: 0.5 }]);
    let r = read_header(&template(Language::Rust)).unwrap();
    assert_eq!(r, h);
    assert!(read_header("# lucem: input x: cube").is_err());
    assert_eq!(read_crates("// lucem: crate rayon = \"1\"\n// lucem: crate image = { version = \"0.25\", features = [\"png\"] }\nfn main() {}").unwrap(), vec!["rayon = \"1\"".to_string(), "image = { version = \"0.25\", features = [\"png\"] }".to_string()]);
    assert!(read_crates("// lucem: crate bad name = \"1\"").is_err());
    assert!(read_header("// lucem: crate rayon = \"1\"\n// lucem: output mask").is_ok());
}

fn has(cmd: impl AsRef<std::ffi::OsStr>, args: &[&str]) -> bool {
    Command::new(cmd).args(args).output().is_ok_and(|o| o.status.success())
}

/// Whether Python (through uv when it is set) runs with `args`.
fn has_python(args: &[&str]) -> bool {
    crate::data::tools::python_command().args(args).output().is_ok_and(|o| o.status.success())
}

fn run_template(lang: Language) -> HostArray {
    let dir = std::env::temp_dir().join(format!("lucem-test-scripts-{}-{}", std::process::id(), lang.extension()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = new_script(&dir, lang).unwrap();
    let h = read_header(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let image = HostArray { width: 3, height: 2, data: vec![0.1, 0.9, 0.4, 0.6, 0.2, 1.0] };
    let out = run_node(&path, &[("image".into(), PortType::Image, image)], &h.params, h.output).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    out
}

/// The Rust template, compiled and run (skipped without rustc).
#[test]
fn the_rust_template_runs() {
    if !has(rustc(), &["--version"]) {
        eprintln!("skipped: no rustc");
        return;
    }
    let out = run_template(Language::Rust);
    assert_eq!((out.width, out.height), (3, 2));
    assert_eq!(out.data, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
}

/// A Rust script with a crate from crates.io, built with cargo (needs the network: run with
/// `--ignored`).
#[test]
#[ignore = "downloads a crate"]
fn a_rust_script_uses_a_crate() {
    let dir = std::env::temp_dir().join(format!("lucem-test-crate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("crate_node.rs");
    std::fs::write(&path, "// lucem: input image: image\n// lucem: crate libm = \"0.2\"\n// lucem: output image\npub fn run(inputs: &Inputs, _: &Params) -> Result<Array, String> {\n    let image = inputs.get(\"image\").ok_or(\"no image\")?;\n    Ok(image.map(|v| libm::floorf(v * 10.0)))\n}\n").unwrap();
    let h = read_header(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let image = HostArray { width: 3, height: 1, data: vec![0.14, 0.95, 0.5] };
    let out = run_node(&path, &[("image".into(), PortType::Image, image)], &h.params, h.output).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out.data, vec![1.0, 9.0, 5.0]);
}

/// The Python template (skipped without python3 and NumPy).
#[test]
fn the_python_template_runs() {
    if !has_python(&["-c", "import numpy"]) {
        eprintln!("skipped: no python3 with NumPy");
        return;
    }
    let out = run_template(Language::Python);
    assert_eq!(out.data, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
}

/// Table code in Rust and Python (each skipped when its tool is missing).
#[test]
fn table_cells_run() {
    let csv = "id,class,area\na1,Region,12.5\na2,Tumor,3\n";
    if has(rustc(), &["--version"]) {
        let out = run_table(Language::Rust, table_template(Language::Rust), csv).unwrap();
        assert!(out.contains("a1") && !out.contains("a2"), "{out}");
    }
    if has_python(&["--version"]) {
        let out = run_table(Language::Python, "result = df\n", csv).unwrap();
        assert!(out.contains("a2"), "{out}");
    }
}

#[test]
fn npy_round_trips() {
    let a = HostArray { width: 3, height: 2, data: vec![0.0, 1.5, 2.0, 3.0, 4.0, 5.25] };
    assert_eq!(read_npy(&npy_bytes(&a, false)).unwrap(), a);
    let m = HostArray { width: 2, height: 2, data: vec![0.0, 1.0, 1.0, 0.0] };
    assert_eq!(read_npy(&npy_bytes(&m, true)).unwrap(), m);
}

#[test]
fn plugin_header_and_pep723_deps_parse() {
    let src = r#"# /// script
# dependencies = ["numpy", "scipy", "scikit-image"]
# ///
# lucem: name = "Membrane Enhance"
# lucem: family = "Filter"
# lucem: description = "DoG membrane enhancement"
# lucem: halo = 12
# lucem: input image: image
# lucem: param sigma = 1.5
# lucem: output image
"#;
    let h = read_header(src).unwrap();
    assert_eq!(h.name.as_deref(), Some("Membrane Enhance"));
    assert_eq!(h.family.as_deref(), Some("Filter"));
    assert_eq!(h.description.as_deref(), Some("DoG membrane enhancement"));
    assert_eq!(h.halo, 12);
    assert_eq!(h.inputs.len(), 1);
    assert_eq!(h.params.len(), 1);
    assert_eq!(read_python_deps(src), vec!["numpy", "scikit-image", "scipy"]);
}
