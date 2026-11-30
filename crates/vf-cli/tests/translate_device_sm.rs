//! The `translate` subcommand targets the device `VF_DEVICE_SM` names, as the `adapt`
//! subcommand (the proxy's policy) already does: the subcommand ignored the variable and
//! translated for the stock sm_70 whatever the machine said.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A directory with the corpus kernel (a plain sm_75 cubin) under a name of its own.
fn directory() -> PathBuf {
    let tmp = Command::new("mktemp").arg("-d").output().unwrap();
    assert!(tmp.status.success());
    let dir = PathBuf::from(std::str::from_utf8(&tmp.stdout).unwrap().trim());
    let cubin = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/kernels/translate/k_memory.sm75.cubin"
    );
    fs::copy(cubin, dir.join("kernel.sm75.cubin")).unwrap();
    dir
}

/// `vf-translate ARG...` with the environment given; its standard output.
fn run(dir: &Path, args: &[&str], env: &[(&str, &str)]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_vf-translate"))
        .current_dir(dir)
        .envs(env.iter().copied())
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "vf-translate {:?} ended {:?}: {}",
        args,
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// What the translated cubin says it is (`vf-translate inspect`'s architecture word).
fn translated_sm(dir: &Path, name: &str) -> String {
    let out = run(dir, &["inspect", name], &[]);
    let line = out
        .lines()
        .find(|l| l.contains("cubin for sm_"))
        .unwrap_or_else(|| panic!("inspect said: {out}"));
    line[line.find("cubin for sm_").unwrap()..].trim().to_string()
}

#[test]
fn translate_targets_the_device_sm_the_environment_names() {
    let dir = directory();
    run(
        &dir,
        &["translate", "kernel.sm75.cubin", "sm61.cubin"],
        &[("VF_DEVICE_SM", "61")],
    );
    assert_eq!(
        translated_sm(&dir, "sm61.cubin"),
        "cubin for sm_61",
        "VF_DEVICE_SM=61: the translation targets Pascal, as adapt's does"
    );
    // Without the variable the stock target stands (the sm_70 Volta path, byte for byte what
    // the subcommand did).
    run(&dir, &["translate", "kernel.sm75.cubin", "sm70.cubin"], &[]);
    assert_eq!(
        translated_sm(&dir, "sm70.cubin"),
        "cubin for sm_70",
        "no VF_DEVICE_SM: the stock target"
    );
    // A value the layer does not take is ignored, as the proxy's policy ignores it: the stock
    // target stands.
    run(
        &dir,
        &["translate", "kernel.sm75.cubin", "other.cubin"],
        &[("VF_DEVICE_SM", "86")],
    );
    assert_eq!(
        translated_sm(&dir, "other.cubin"),
        "cubin for sm_70",
        "VF_DEVICE_SM=86: not a target the layer has, ignored"
    );
    // The two targets really produce different images.
    let a = fs::read(dir.join("sm61.cubin")).unwrap();
    let b = fs::read(dir.join("sm70.cubin")).unwrap();
    assert_ne!(a, b, "the sm_61 and sm_70 translations came out the same");
    fs::remove_dir_all(&dir).unwrap();
}
