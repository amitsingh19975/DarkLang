//! Textual form, matching MLIR's affine printer:
//!
//! ```text
//! affine.map<(d0, d1)[s0] -> (d0 + s0 * 2, d1 floordiv 4)>
//! affine.set<(d0)[s0] : (d0 - 5 >= 0, s0 == 0)>
//! ```

use std::fmt::{self, Write};

use super::{
    expr::{AffineBinOp, AffineExpr, AffineExprId, AffineMapId, AffineSetId},
    store::AffineStore,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Binding {
    /// Top level, or the left side of `+`: sums need no parentheses.
    Weak,
    /// Operand of `*`, `mod`, `floordiv`, `ceildiv`: sums are parenthesised.
    Strong,
}

#[derive(Clone, Copy)]
enum Item {
    Expr(AffineExprId),
    Map(AffineMapId),
    Set(AffineSetId),
}

/// `Display` adapter returned by [`AffineStore::display_expr`] and friends.
pub struct AffineDisplay<'a> {
    store: &'a AffineStore,
    item: Item,
}

impl AffineStore {
    /// An expression on its own, e.g. `d0 + s0 * 2`.
    pub fn display_expr(&self, id: AffineExprId) -> AffineDisplay<'_> {
        AffineDisplay {
            store: self,
            item: Item::Expr(id),
        }
    }

    pub fn display_map(&self, id: AffineMapId) -> AffineDisplay<'_> {
        AffineDisplay {
            store: self,
            item: Item::Map(id),
        }
    }

    pub fn display_set(&self, id: AffineSetId) -> AffineDisplay<'_> {
        AffineDisplay {
            store: self,
            item: Item::Set(id),
        }
    }
}

impl fmt::Display for AffineDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = self.store;
        match self.item {
            Item::Expr(e) => s.write_expr(f, e, Binding::Weak),
            Item::Map(id) => {
                let m = s.map(id);
                f.write_str("affine.map<")?;
                write_signature(f, m.dims, m.symbols)?;
                f.write_str(" -> ")?;
                s.write_list(f, m.results.iter().map(|&r| (r, "")))?;
                f.write_char('>')
            }
            Item::Set(id) => {
                let set = s.set(id);
                f.write_str("affine.set<")?;
                write_signature(f, set.dims, set.symbols)?;
                f.write_str(" : ")?;
                s.write_list(
                    f,
                    set.constraints
                        .iter()
                        .zip(&set.eq_flags)
                        .map(|(&c, &eq)| (c, if eq { " == 0" } else { " >= 0" })),
                )?;
                f.write_char('>')
            }
        }
    }
}

/// `(d0, d1)[s0, s1]`, with no brackets when there are no symbols.
fn write_signature(f: &mut fmt::Formatter<'_>, dims: u32, symbols: u32) -> fmt::Result {
    f.write_char('(')?;
    for i in 0..dims {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "d{i}")?;
    }
    f.write_char(')')?;
    if symbols > 0 {
        f.write_char('[')?;
        for i in 0..symbols {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "s{i}")?;
        }
        f.write_char(']')?;
    }
    Ok(())
}

impl AffineStore {
    /// `(e0<suffix0>, e1<suffix1>, ...)`
    fn write_list<'s>(
        &self,
        f: &mut fmt::Formatter<'_>,
        items: impl Iterator<Item = (AffineExprId, &'s str)>,
    ) -> fmt::Result {
        f.write_char('(')?;
        for (i, (e, suffix)) in items.enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            self.write_expr(f, e, Binding::Weak)?;
            f.write_str(suffix)?;
        }
        f.write_char(')')
    }

    fn write_expr(&self, w: &mut impl Write, id: AffineExprId, enclosing: Binding) -> fmt::Result {
        match *self.expr(id) {
            AffineExpr::Const(v) => write!(w, "{v}"),
            AffineExpr::Dim(p) => write!(w, "d{p}"),
            AffineExpr::Symbol(p) => write!(w, "s{p}"),
            AffineExpr::Binary {
                op: AffineBinOp::Add,
                lhs,
                rhs,
            } => {
                let paren = enclosing == Binding::Strong;
                if paren {
                    w.write_char('(')?;
                }
                self.write_sum(w, lhs, rhs)?;
                if paren {
                    w.write_char(')')?;
                }
                Ok(())
            }
            AffineExpr::Binary { op, lhs, rhs } => {
                self.write_expr(w, lhs, Binding::Strong)?;
                write!(w, " {} ", op.keyword())?;
                self.write_strong_rhs(w, rhs)
            }
        }
    }

    /// Right operand of a strong operator: any binary expression is parenthesised, since
    /// `a * (b * c)` and `a * b * c` are different trees.
    fn write_strong_rhs(&self, w: &mut impl Write, rhs: AffineExprId) -> fmt::Result {
        if matches!(self.expr(rhs), AffineExpr::Binary { .. }) {
            w.write_char('(')?;
            self.write_expr(w, rhs, Binding::Weak)?;
            w.write_char(')')
        } else {
            self.write_expr(w, rhs, Binding::Strong)
        }
    }

    /// `lhs + rhs`, printed as a subtraction when `rhs` is a negative constant or a product
    /// with a negative constant (`d0 - 3`, `d0 - s0`, `d0 - s0 * 2`).
    fn write_sum(&self, w: &mut impl Write, lhs: AffineExprId, rhs: AffineExprId) -> fmt::Result {
        let negated = |v: i64| v.checked_neg().filter(|n| *n > 0);

        match *self.expr(rhs) {
            AffineExpr::Const(c) if negated(c).is_some() => {
                self.write_expr(w, lhs, Binding::Weak)?;
                return write!(w, " - {}", -c);
            }
            AffineExpr::Binary {
                op: AffineBinOp::Mul,
                lhs: x,
                rhs: k,
            } => {
                if let Some(c) = self.as_const(k)
                    && let Some(n) = negated(c)
                {
                    self.write_expr(w, lhs, Binding::Weak)?;
                    w.write_str(" - ")?;
                    self.write_expr(w, x, Binding::Strong)?;
                    if n != 1 {
                        write!(w, " * {n}")?;
                    }
                    return Ok(());
                }
            }
            _ => {}
        }

        self.write_expr(w, lhs, Binding::Weak)?;
        w.write_str(" + ")?;
        // a nested sum on the right keeps its parentheses so the tree round-trips
        self.write_expr(w, rhs, Binding::Strong)
    }
}
