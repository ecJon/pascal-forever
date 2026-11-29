//! Temporary probes, removed when the session ends.
use crate::decode::Decoder;
#[test]
fn probe_lop3_words() {
    let mut dec = Decoder::new(75);
    let w = (0x000fc800078e02ffu128 << 64) | 0x7fffffff05067812u128;
    let mut hi = 0x000fc800078e02ffu64;
    let _ = hi;
    hi = 0x000fc800078e02ff;
    let _ = hi;
    let full = ((0x000fc800078e02ffu64 as u128) << 64) | 0x7fffffff05067812u128;
    if let Some(d) = dec.decode(full) {
        let ops: Vec<String> = d
            .ops
            .iter()
            .map(|(n, v)| format!("{}={v:#x}", crate::generated::fields::OP_NAMES[*n as usize]))
            .collect();
        println!("LOP3: class={} ops {ops:?}", d.name);
    }
}
