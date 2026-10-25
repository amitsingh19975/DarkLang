#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Op {
    AfineMap,
    AffineSet,
}

impl Op {
    pub(super) fn parse(s: &str) -> Option<Op> {
        return Some(match s {
            "affine.map" => Op::AfineMap,
            "affine.set" => Op::AffineSet,
            _ => return None,
        });
    }
}
