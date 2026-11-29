//! probe
use super::*;
#[test]
fn probe_now() {
    let original = include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin");
    let opts = Options {
        target_sm: 61,
        ..Options::default()
    };
    let result = translate_with_options(original, false, &opts).unwrap();
    let ok = result.report.iter().filter(|f| f.refused.is_none()).count();
    println!("TRANSLATED: {} / {}", ok, result.report.len());
    for f in result.report.iter().filter(|f| f.refused.is_some()) {
        println!("BLOCKED {}: {}", f.name, f.refused.as_ref().unwrap());
    }
}
