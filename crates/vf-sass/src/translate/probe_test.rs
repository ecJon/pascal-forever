//! Temporary probes, removed when the session ends.
use super::*;
#[test]
fn probe_state4() {
    let original = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(original, false, &opts).unwrap();
    for f in &result.report {
        println!(
            "{:20} {}",
            f.name,
            f.refused.as_ref().map(|r| r.as_str()).unwrap_or("ok")
        );
    }
}
