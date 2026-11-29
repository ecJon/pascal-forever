//! probe
use super::*;
use crate::decode::Decoder;
#[test]
fn probe_now() {
    // the block_sum STS: the rule's produce and its SM61 decode
    let idx = crate::rule::find_rule_61("sts__sImmOffset", "STS").expect("the sts rule exists");
    let record: u128 = 0x004fe800000048000000000007007388;
    match crate::rule::apply_61(idx, record, &|u| Some(u), &Some) {
        crate::rule::Applied::Word(w) => {
            println!("STS produced: lo={:#018x} hi={:#018x}", w as u64, (w >> 64) as u64);
            let mut dec = Decoder::new(61);
            match dec.decode(w) {
                Some(d) => println!("SM61 decode: name={} late={}", d.name, d.kind.is_late()),
                None => println!("SM61 decode: NONE"),
            }
        }
        other => println!("STS refused: {:?}", other),
    }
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
