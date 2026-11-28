//! The sm_75 -> sm_61 rules as generated from rules-sm61.tsv: every rule_of row points at a real
//! sm_75 class (its id, in SM75_CLASSES order) and a real sm_61 class (by name); every
//! pre-computed rule's field moves reference fields the tables define; the mode-dispatch rows of
//! shf and shfl are present.

use vf_tables::classes::SM75_CLASSES;
use vf_tables::pascal::*;

#[test]
fn rule_of_rows_are_real() {
    assert!(!SM61_RULE_OF.is_empty());
    for (id, target) in SM61_RULE_OF.iter() {
        assert!((*id as usize) < SM75_CLASSES.len(), "sm75 class id {} out of range", id);
        assert!(
            SM61_CLASSES.iter().any(|c| c.0 == *target),
            "rule_of target {} is not an sm_61 class",
            target
        );
    }
    // The mode-dispatch rows the corpus audit called out: shf and shfl rules present, with
    // their Maxwell targets (the per-mode refinement is the translator's work).
    assert!(
        SM61_RULE_OF.iter().any(|(_, t)| *t == "SHF_L_reg" || *t == "SHF_R_reg"),
        "no shf rule"
    );
    assert!(
        SM61_RULE_OF
            .iter()
            .any(|(_, t)| *t == "b_SHFL" || *t == "c_SHFL" || *t == "c_b_SHFL"),
        "no shfl rule"
    );
}

#[test]
fn precomputed_rules_reference_real_fields() {
    assert!(!SM61_RULES.is_empty());
    for r in SM61_RULES.iter() {
        let (
            sm75_name,
            sm61_name,
            _fixed_lo,
            _fixed_hi,
            moves_off,
            moves_len,
            allowed_off,
            allowed_len,
            dropped_off,
            dropped_len,
            _drop_key,
        ) = *r;
        assert!(
            SM75_CLASSES.iter().any(|c| c.0 == sm75_name),
            "rule source {} is not an sm_75 class",
            sm75_name
        );
        assert!(
            SM61_CLASSES.iter().any(|c| c.0 == sm61_name),
            "rule target {} is not an sm_61 class",
            sm61_name
        );
        for k in 0..moves_len as usize {
            let (sf, df, _conv) = SM61_RULE_MOVES[moves_off as usize + k];
            assert!(
                (sf as usize) < SM61_FIELD_BITS.len(),
                "rule {}: src field {}",
                sm75_name,
                sf
            );
            assert!(
                (df as usize) < SM61_FIELD_BITS.len(),
                "rule {}: dst field {}",
                sm75_name,
                df
            );
        }
        for k in 0..allowed_len as usize {
            let (fid, values_off) = SM61_RULE_ALLOWED[allowed_off as usize + k];
            assert!((fid as usize) < SM61_FIELD_BITS.len());
            assert!(
                (values_off as usize) < SM61_RULE_ALLOWED_VALUES.len(),
                "rule {}: allowed values offset out of range",
                sm75_name
            );
        }
        for k in 0..dropped_len as usize {
            let (_key, fid) = SM61_RULE_DROPPED[dropped_off as usize + k];
            assert!((fid as usize) < SM61_FIELD_BITS.len());
        }
        let _ = fixed_lo;
        let _ = fixed_hi;
    }
}
