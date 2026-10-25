use dark_lang_common::concurrent_pool::ConcurrentPool;
use smallvec::SmallVec;

use super::{
    expr::{AffineBinOp, AffineError, AffineExpr, AffineExprId, AffineMapId, AffineSetId},
    map::{AffineMap, AffineSet},
};

type Result<T> = std::result::Result<T, AffineError>;

/// Per-context store of hash-consed affine expressions, maps and sets.
///
/// Reach it with `ctx.extension::<AffineStore>()`. Attribute values reference its contents
/// through the 8-byte `DialectPayload` of `AttrValue::Dialect`.
///
/// Expression builders (`add`, `mul`, ...) fold constants and canonicalise (constant on the
/// right, `(x + c1) + c2 -> x + (c1 + c2)`, ...), so structurally different spellings of the
/// same simple expression intern to one id. They reject non-affine input; see [`AffineError`].
pub struct AffineStore {
    exprs: ConcurrentPool<AffineExpr, AffineExprId>,
    maps: ConcurrentPool<AffineMap, AffineMapId>,
    sets: ConcurrentPool<AffineSet, AffineSetId>,
}

impl Default for AffineStore {
    fn default() -> Self {
        Self {
            exprs: ConcurrentPool::new(),
            maps: ConcurrentPool::new(),
            sets: ConcurrentPool::new(),
        }
    }
}

// MARK: Lookup
impl AffineStore {
    pub fn expr(&self, id: AffineExprId) -> &AffineExpr {
        self.exprs.get(id)
    }

    pub fn map(&self, id: AffineMapId) -> &AffineMap {
        self.maps.get(id)
    }

    pub fn set(&self, id: AffineSetId) -> &AffineSet {
        self.sets.get(id)
    }

    pub fn expr_count(&self) -> usize {
        self.exprs.len()
    }

    pub fn as_const(&self, id: AffineExprId) -> Option<i64> {
        match self.expr(id) {
            AffineExpr::Const(v) => Some(*v),
            _ => None,
        }
    }

    /// No dimension appears anywhere in `id` (constants and symbols only).
    pub fn is_symbolic_or_const(&self, id: AffineExprId) -> bool {
        match self.expr(id) {
            AffineExpr::Const(_) | AffineExpr::Symbol(_) => true,
            AffineExpr::Dim(_) => false,
            AffineExpr::Binary { lhs, rhs, .. } => {
                self.is_symbolic_or_const(*lhs) && self.is_symbolic_or_const(*rhs)
            }
        }
    }

    /// Largest `d<pos>` / `s<pos>` mentioned, as `(dims needed, symbols needed)`.
    pub fn arity_of(&self, id: AffineExprId) -> (u32, u32) {
        match self.expr(id) {
            AffineExpr::Const(_) => (0, 0),
            AffineExpr::Dim(p) => (p + 1, 0),
            AffineExpr::Symbol(p) => (0, p + 1),
            AffineExpr::Binary { lhs, rhs, .. } => {
                let (ld, ls) = self.arity_of(*lhs);
                let (rd, rs) = self.arity_of(*rhs);
                (ld.max(rd), ls.max(rs))
            }
        }
    }
}

// MARK: Expression builders
impl AffineStore {
    fn intern(&self, e: AffineExpr) -> AffineExprId {
        self.exprs.intern(e)
    }

    fn binary(&self, op: AffineBinOp, lhs: AffineExprId, rhs: AffineExprId) -> AffineExprId {
        self.intern(AffineExpr::Binary { op, lhs, rhs })
    }

    /// `(op, lhs, rhs)` when `id` is a binary expression.
    fn as_binary(&self, id: AffineExprId) -> Option<(AffineBinOp, AffineExprId, AffineExprId)> {
        match self.expr(id) {
            AffineExpr::Binary { op, lhs, rhs } => Some((*op, *lhs, *rhs)),
            _ => None,
        }
    }

    /// `(lhs, c)` when `id` is `lhs <op> c` for a constant `c`.
    fn with_const_rhs(&self, id: AffineExprId, want: AffineBinOp) -> Option<(AffineExprId, i64)> {
        let (op, lhs, rhs) = self.as_binary(id)?;
        (op == want).then_some(())?;
        Some((lhs, self.as_const(rhs)?))
    }

    pub fn constant(&self, value: i64) -> AffineExprId {
        self.intern(AffineExpr::Const(value))
    }

    pub fn dim(&self, pos: u32) -> AffineExprId {
        self.intern(AffineExpr::Dim(pos))
    }

    pub fn symbol(&self, pos: u32) -> AffineExprId {
        self.intern(AffineExpr::Symbol(pos))
    }

    pub fn add(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        if let (Some(a), Some(b)) = (self.as_const(lhs), self.as_const(rhs)) {
            return Ok(self.constant(a.checked_add(b).ok_or(AffineError::Overflow)?));
        }

        // constant on the right
        let (lhs, rhs) = if self.as_const(lhs).is_some() {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };

        if let Some(c2) = self.as_const(rhs) {
            if c2 == 0 {
                return Ok(lhs);
            }
            // (x + c1) + c2 -> x + (c1 + c2)
            if let Some((x, c1)) = self.with_const_rhs(lhs, AffineBinOp::Add) {
                let c = c1.checked_add(c2).ok_or(AffineError::Overflow)?;
                return self.add(x, self.constant(c));
            }
            return Ok(self.binary(AffineBinOp::Add, lhs, rhs));
        }

        // x + x -> x * 2
        if lhs == rhs {
            return self.mul(lhs, self.constant(2));
        }
        // keep constants outermost: (x + c) + y -> (x + y) + c ; x + (y + c) -> (x + y) + c
        if let Some((x, c)) = self.with_const_rhs(lhs, AffineBinOp::Add) {
            return self.add(self.add(x, rhs)?, self.constant(c));
        }
        if let Some((y, c)) = self.with_const_rhs(rhs, AffineBinOp::Add) {
            return self.add(self.add(lhs, y)?, self.constant(c));
        }
        Ok(self.binary(AffineBinOp::Add, lhs, rhs))
    }

    pub fn neg(&self, e: AffineExprId) -> Result<AffineExprId> {
        self.mul(e, self.constant(-1))
    }

    pub fn sub(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        self.add(lhs, self.neg(rhs)?)
    }

    pub fn mul(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        if !self.is_symbolic_or_const(lhs) && !self.is_symbolic_or_const(rhs) {
            return Err(AffineError::NonAffineMul);
        }
        if let (Some(a), Some(b)) = (self.as_const(lhs), self.as_const(rhs)) {
            return Ok(self.constant(a.checked_mul(b).ok_or(AffineError::Overflow)?));
        }

        // constant on the right, then the symbolic side on the right
        let (mut lhs, mut rhs) = (lhs, rhs);
        if self.as_const(lhs).is_some() {
            std::mem::swap(&mut lhs, &mut rhs);
        }
        if self.as_const(rhs).is_none() && !self.is_symbolic_or_const(rhs) {
            std::mem::swap(&mut lhs, &mut rhs);
        }

        if let Some(c) = self.as_const(rhs) {
            match c {
                0 => return Ok(self.constant(0)),
                1 => return Ok(lhs),
                _ => {}
            }
            // (x * c1) * c -> x * (c1 * c)
            if let Some((x, c1)) = self.with_const_rhs(lhs, AffineBinOp::Mul) {
                let k = c1.checked_mul(c).ok_or(AffineError::Overflow)?;
                return self.mul(x, self.constant(k));
            }
        }
        Ok(self.binary(AffineBinOp::Mul, lhs, rhs))
    }

    /// Validates a divisor: symbolic-or-constant, and a positive constant if constant.
    fn divisor(&self, rhs: AffineExprId) -> Result<Option<i64>> {
        if !self.is_symbolic_or_const(rhs) {
            return Err(AffineError::NonAffineDivisor);
        }
        match self.as_const(rhs) {
            Some(d) if d <= 0 => Err(AffineError::NonPositiveDivisor(d)),
            other => Ok(other),
        }
    }

    pub fn floordiv(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        let d = self.divisor(rhs)?;
        if let (Some(a), Some(d)) = (self.as_const(lhs), d) {
            return Ok(self.constant(floor_div(a, d)));
        }
        if let Some(d) = d {
            if d == 1 {
                return Ok(lhs);
            }
            // (x * c) floordiv d, d | c -> x * (c / d)
            if let Some((x, c)) = self.with_const_rhs(lhs, AffineBinOp::Mul) {
                if c % d == 0 {
                    return self.mul(x, self.constant(c / d));
                }
            }
            // (x floordiv c1) floordiv d -> x floordiv (c1 * d)
            if let Some((x, c1)) = self.with_const_rhs(lhs, AffineBinOp::FloorDiv) {
                let k = c1.checked_mul(d).ok_or(AffineError::Overflow)?;
                return self.floordiv(x, self.constant(k));
            }
        }
        Ok(self.binary(AffineBinOp::FloorDiv, lhs, rhs))
    }

    pub fn ceildiv(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        let d = self.divisor(rhs)?;
        if let (Some(a), Some(d)) = (self.as_const(lhs), d) {
            return Ok(self.constant(ceil_div(a, d)));
        }
        if let Some(d) = d {
            if d == 1 {
                return Ok(lhs);
            }
            if let Some((x, c)) = self.with_const_rhs(lhs, AffineBinOp::Mul) {
                if c % d == 0 {
                    return self.mul(x, self.constant(c / d));
                }
            }
            if let Some((x, c1)) = self.with_const_rhs(lhs, AffineBinOp::CeilDiv) {
                let k = c1.checked_mul(d).ok_or(AffineError::Overflow)?;
                return self.ceildiv(x, self.constant(k));
            }
        }
        Ok(self.binary(AffineBinOp::CeilDiv, lhs, rhs))
    }

    /// `lhs mod rhs`.
    pub fn rem(&self, lhs: AffineExprId, rhs: AffineExprId) -> Result<AffineExprId> {
        let d = self.divisor(rhs)?;
        if let (Some(a), Some(d)) = (self.as_const(lhs), d) {
            return Ok(self.constant(a.rem_euclid(d)));
        }
        if let Some(d) = d {
            if d == 1 {
                return Ok(self.constant(0));
            }
            // (x * c) mod d, d | c -> 0
            if let Some((_, c)) = self.with_const_rhs(lhs, AffineBinOp::Mul) {
                if c % d == 0 {
                    return Ok(self.constant(0));
                }
            }
            // (x mod c1) mod d, d | c1 -> x mod d
            if let Some((x, c1)) = self.with_const_rhs(lhs, AffineBinOp::Mod) {
                if c1 % d == 0 {
                    return self.rem(x, rhs);
                }
            }
        }
        Ok(self.binary(AffineBinOp::Mod, lhs, rhs))
    }
}

// MARK: Maps and sets
impl AffineStore {
    fn check_bounds(&self, e: AffineExprId, dims: u32, symbols: u32) -> Result<()> {
        let (d, s) = self.arity_of(e);
        if d > dims {
            return Err(AffineError::OutOfRange {
                kind: "dimension",
                pos: d - 1,
                arity: dims,
            });
        }
        if s > symbols {
            return Err(AffineError::OutOfRange {
                kind: "symbol",
                pos: s - 1,
                arity: symbols,
            });
        }
        Ok(())
    }

    /// Interns `(d0..dims)[s0..symbols] -> (results)`.
    pub fn make_map(
        &self,
        dims: u32,
        symbols: u32,
        results: impl IntoIterator<Item = AffineExprId>,
    ) -> Result<AffineMapId> {
        let results: SmallVec<[AffineExprId; 4]> = results.into_iter().collect();
        for &r in &results {
            self.check_bounds(r, dims, symbols)?;
        }
        Ok(self.maps.intern(AffineMap {
            dims,
            symbols,
            results,
        }))
    }

    /// `(d0..dims) -> (d0..dims)`
    pub fn identity_map(&self, dims: u32) -> AffineMapId {
        let results: SmallVec<[AffineExprId; 4]> = (0..dims).map(|p| self.dim(p)).collect();
        self.maps.intern(AffineMap {
            dims,
            symbols: 0,
            results,
        })
    }

    /// Interns `(d0..dims)[s0..symbols] : (constraints)`; `constraints` pairs each expression
    /// with `true` for `== 0` or `false` for `>= 0`.
    pub fn make_set(
        &self,
        dims: u32,
        symbols: u32,
        constraints: impl IntoIterator<Item = (AffineExprId, bool)>,
    ) -> Result<AffineSetId> {
        let (mut exprs, mut flags) = (SmallVec::new(), SmallVec::new());
        for (e, is_eq) in constraints {
            self.check_bounds(e, dims, symbols)?;
            exprs.push(e);
            flags.push(is_eq);
        }
        Ok(self.sets.intern(AffineSet {
            dims,
            symbols,
            constraints: exprs,
            eq_flags: flags,
        }))
    }

    /// Like [`make_set`](Self::make_set) from already-separated constraint and flag lists.
    pub fn make_set_parts(
        &self,
        dims: u32,
        symbols: u32,
        constraints: &[AffineExprId],
        eq_flags: &[bool],
    ) -> Result<AffineSetId> {
        if constraints.len() != eq_flags.len() {
            return Err(AffineError::ConstraintFlagMismatch {
                constraints: constraints.len(),
                flags: eq_flags.len(),
            });
        }
        self.make_set(
            dims,
            symbols,
            constraints.iter().copied().zip(eq_flags.iter().copied()),
        )
    }
}

// MARK: Evaluation
impl AffineStore {
    /// Evaluate with concrete dimension and symbol values. `None` on division by zero,
    /// overflow, or a missing value.
    pub fn eval(&self, id: AffineExprId, dims: &[i64], symbols: &[i64]) -> Option<i64> {
        match self.expr(id) {
            AffineExpr::Const(v) => Some(*v),
            AffineExpr::Dim(p) => dims.get(*p as usize).copied(),
            AffineExpr::Symbol(p) => symbols.get(*p as usize).copied(),
            AffineExpr::Binary { op, lhs, rhs } => {
                let a = self.eval(*lhs, dims, symbols)?;
                let b = self.eval(*rhs, dims, symbols)?;
                match op {
                    AffineBinOp::Add => a.checked_add(b),
                    AffineBinOp::Mul => a.checked_mul(b),
                    AffineBinOp::FloorDiv => (b != 0).then(|| floor_div(a, b)),
                    AffineBinOp::CeilDiv => (b != 0).then(|| ceil_div(a, b)),
                    AffineBinOp::Mod => (b != 0).then(|| a - b * floor_div(a, b)),
                }
            }
        }
    }

    pub fn eval_map(&self, id: AffineMapId, dims: &[i64], symbols: &[i64]) -> Option<Vec<i64>> {
        self.map(id)
            .results
            .iter()
            .map(|&r| self.eval(r, dims, symbols))
            .collect()
    }

    /// Whether every constraint of the set holds at the given point.
    pub fn set_contains(&self, id: AffineSetId, dims: &[i64], symbols: &[i64]) -> Option<bool> {
        let set = self.set(id);
        for (&c, &is_eq) in set.constraints.iter().zip(&set.eq_flags) {
            let v = self.eval(c, dims, symbols)?;
            if if is_eq { v != 0 } else { v < 0 } {
                return Some(false);
            }
        }
        Some(true)
    }
}

fn floor_div(a: i64, b: i64) -> i64 {
    let q = a.wrapping_div(b);
    if a.wrapping_rem(b) != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

fn ceil_div(a: i64, b: i64) -> i64 {
    let q = a.wrapping_div(b);
    if a.wrapping_rem(b) != 0 && ((a < 0) == (b < 0)) {
        q + 1
    } else {
        q
    }
}
