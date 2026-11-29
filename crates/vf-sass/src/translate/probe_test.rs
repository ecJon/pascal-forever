//! probe
use super::*;
use crate::decode::Decoder;
#[test]
fn probe_now() {
    // warp_sum's tail: the ULDC and the word after it
    let w: u128 = 0x000fe2000c11470400000004ff00798e;
    let mut dec = Decoder::new(75);
    let d = dec.decode(w);
    println!(
        "sm75 decode of 0x000fe2000c11470400000004ff00798e: {:?}",
        d.as_ref().map(|x| &x.name)
    );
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
