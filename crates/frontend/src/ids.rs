use dark_lang_common::define_index;
use dark_lang_common::value_store::{IdentifierId, SharedValueStores, StringLiteralId};

define_index!(FileId {});
define_index!(EntityId {});
define_index!(PackageId {});
define_index!(TaskId {});
define_index!(TypeId {});

/// Pre-interned identifiers and strings used on compiler hot paths (one integer compare, zero TLS/hash lookups).
pub struct CommonIds {
    // Attributes, flavours, visibility
    pub compiler: IdentifierId,
    pub private: IdentifierId,
    pub file: IdentifierId,
    pub operator: IdentifierId,
    pub ir: IdentifierId,
    pub syntax: IdentifierId,
    pub op: IdentifierId,
    pub trait_: IdentifierId,
    // Types, modes, repr words
    pub self_: IdentifierId,
    pub self_type: IdentifierId,
    pub type_kw: IdentifierId,
    pub type_field: IdentifierId,
    pub c: IdentifierId,
    pub packed: IdentifierId,
    pub opaque: IdentifierId,
    pub transparent: IdentifierId,
    pub comptime: IdentifierId,
    pub in_: IdentifierId,
    pub inout: IdentifierId,
    pub out: IdentifierId,
    pub move_: IdentifierId,
    // Builtin type builders & queries
    pub integer: IdentifierId,
    pub index: IdentifierId,
    pub mask: IdentifierId,
    pub float: IdentifierId,
    pub never: IdentifierId,
    pub array: IdentifierId,
    pub ptr: IdentifierId,
    pub is: IdentifierId,
    pub base: IdentifierId,
    pub spec: IdentifierId,
    pub make: IdentifierId,
    pub signed: IdentifierId,
    pub unsigned: IdentifierId,
    pub bits: IdentifierId,
    pub lanes: IdentifierId,
    pub format: IdentifierId,
    pub f16: IdentifierId,
    pub bf16: IdentifierId,
    pub f32: IdentifierId,
    pub f64: IdentifierId,
    pub f128: IdentifierId,
    // Iteration & operators
    pub iter: IdentifierId,
    pub iter_mut: IdentifierId,
    pub into_iter: IdentifierId,
    pub next: IdentifierId,
    pub from_text: IdentifierId,
    pub minus: IdentifierId,
    pub dot_star: IdentifierId,
    pub subscript: IdentifierId,
    // IR layout field names
    pub tag_str: StringLiteralId,
    pub payload_str: StringLiteralId,
}

impl CommonIds {
    pub fn new(stores: &SharedValueStores) -> Self {
        let ids = stores.identifiers();
        let strs = stores.string_literals();
        let w = |s: &str| ids.intern(s);
        CommonIds {
            compiler: w("compiler"),
            private: w("private"),
            file: w("file"),
            operator: w("operator"),
            ir: w("ir"),
            syntax: w("syntax"),
            op: w("op"),
            trait_: w("trait"),
            self_: w("self"),
            self_type: w("Self"),
            type_kw: w("type"),
            type_field: w("Type"),
            c: w("c"),
            packed: w("packed"),
            opaque: w("opaque"),
            transparent: w("transparent"),
            comptime: w("comptime"),
            in_: w("in"),
            inout: w("inout"),
            out: w("out"),
            move_: w("move"),
            integer: w("integer"),
            index: w("index"),
            mask: w("mask"),
            float: w("float"),
            never: w("never"),
            array: w("array"),
            ptr: w("ptr"),
            is: w("is"),
            base: w("base"),
            spec: w("spec"),
            make: w("make"),
            signed: w("signed"),
            unsigned: w("unsigned"),
            bits: w("bits"),
            lanes: w("lanes"),
            format: w("format"),
            f16: w("f16"),
            bf16: w("bf16"),
            f32: w("f32"),
            f64: w("f64"),
            f128: w("f128"),
            iter: w("iter"),
            iter_mut: w("iterMut"),
            into_iter: w("intoIter"),
            next: w("next"),
            from_text: w("fromText"),
            minus: w("-"),
            dot_star: w(".*"),
            subscript: w("[]"),
            tag_str: strs.intern("tag"),
            payload_str: strs.intern("payload"),
        }
    }
}
