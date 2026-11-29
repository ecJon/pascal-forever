//! A per-kernel status print for both corpora (the counts themselves are pinned in tests.rs).
use super::*;
#[test]
fn probe_now() {
    let corpora: Vec<(&str, &[u8])> = vec![
        (
            "k_basic.135.sm75.cubin",
            include_bytes!("../../../../tests/kernels/k_basic.135.sm75.cubin"),
        ),
        (
            "k_basic.129.sm75.cubin",
            include_bytes!("../../../../tests/kernels/k_basic.129.sm75.cubin"),
        ),
    ];
    for (name, bytes) in corpora {
        let opts = Options {
            target_sm: 61,
            ..Options::default()
        };
        let result = translate_with_options(bytes, false, &opts).unwrap();
        let ok = result.report.iter().filter(|f| f.refused.is_none()).count();
        println!("TRANSLATED {name}: {} / {}", ok, result.report.len());
        for f in result.report.iter().filter(|f| f.refused.is_some()) {
            println!("BLOCKED {}: {}", f.name, f.refused.as_ref().unwrap());
        }
    }
}
