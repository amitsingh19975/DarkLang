//! Expressions of the console: `%name` (a value of the selected frame), `$` / `$N` (the print history), numbers, C-like operators, casts and
//! dereferences of the program's memory: `*(i32*)%p`, `(u8)%x + 1`, `%a * 2 > %b`.

use dark_lang_dil::vm::Value;

use crate::memory;

/// A scalar type of memory or a cast.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl Ty {
    pub fn parse(name: &str) -> Option<Ty> {
        Some(match name {
            "i8" | "char" => Ty::I8,
            "i16" | "short" => Ty::I16,
            "i32" | "int" => Ty::I32,
            "i64" | "long" | "index" | "ptr" => Ty::I64,
            "u8" | "uchar" => Ty::U8,
            "u16" | "ushort" => Ty::U16,
            "u32" | "uint" => Ty::U32,
            "u64" | "ulong" => Ty::U64,
            "f32" | "float" => Ty::F32,
            "f64" | "double" => Ty::F64,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            _ => 8,
        }
    }

    pub fn from_bytes(self, b: &[u8]) -> Value {
        let mut w = [0u8; 8];
        w[..self.size()].copy_from_slice(&b[..self.size()]);
        let n = u64::from_le_bytes(w);
        match self {
            Ty::I8 => Value::Int(n as u8 as i8 as i64),
            Ty::I16 => Value::Int(n as u16 as i16 as i64),
            Ty::I32 => Value::Int(n as u32 as i32 as i64),
            Ty::I64 | Ty::U64 => Value::Int(n as i64),
            Ty::U8 | Ty::U16 | Ty::U32 => Value::Int(n as i64),
            Ty::F32 => Value::Float(f32::from_bits(n as u32) as f64),
            Ty::F64 => Value::Float(f64::from_bits(n)),
        }
    }

    pub fn to_bytes(self, v: &Value) -> Result<Vec<u8>, String> {
        let n = match (self, v) {
            (Ty::F32, Value::Float(f)) => (*f as f32).to_bits() as u64,
            (Ty::F64, Value::Float(f)) => f.to_bits(),
            (Ty::F32, Value::Int(i)) => (*i as f32).to_bits() as u64,
            (Ty::F64, Value::Int(i)) => (*i as f64).to_bits(),
            (_, Value::Int(i)) => *i as u64,
            (_, Value::Float(f)) => *f as i64 as u64,
            _ => return Err("only integers and floats can be written".into()),
        };
        Ok(n.to_le_bytes()[..self.size()].to_vec())
    }

    pub fn cast(self, v: &Value) -> Result<Value, String> {
        Ok(self.from_bytes(&self.to_bytes(v)?))
    }
}

/// What expressions can see.
pub struct Scope<'a> {
    /// The value named `name` in the selected frame.
    pub lookup: &'a dyn Fn(&str) -> Option<Value>,
    /// The print history (`$1` is the first).
    pub history: &'a [Value],
}

pub fn eval(src: &str, scope: &Scope<'_>) -> Result<Value, String> {
    let tokens = lex(src)?;
    let mut p = Parser {
        tokens,
        at: 0,
        scope,
    };
    let (v, _) = p.binary(0)?;
    if p.at != p.tokens.len() {
        return Err(format!("unexpected `{}`", p.tokens[p.at].text()));
    }
    Ok(v)
}

/// Parses `*(T*)addr`-style targets for `set` and `watch -l`: the type and the address.
pub fn parse_place(src: &str, scope: &Scope<'_>) -> Result<Option<(Ty, usize)>, String> {
    let src = src.trim();
    let Some(rest) = src.strip_prefix('*') else {
        return Ok(None);
    };
    let rest = rest.trim_start();
    let (ty, addr) = if let Some(inner) = rest.strip_prefix('(') {
        let close = inner.find(')').ok_or("a cast is not closed")?;
        let name = inner[..close].trim().trim_end_matches('*').trim();
        (
            Ty::parse(name).ok_or_else(|| format!("unknown type `{name}`"))?,
            &inner[close + 1..],
        )
    } else {
        (Ty::I64, rest)
    };
    let a = eval(addr, scope)?;
    match a {
        Value::Int(a) => Ok(Some((ty, a as u64 as usize))),
        _ => Err("an address is an integer".into()),
    }
}

#[derive(Clone, Debug)]
enum Tok {
    Int(i64),
    Float(f64),
    Name(String),
    History(Option<usize>),
    Op(String),
    Word(String),
}

impl Tok {
    fn text(&self) -> String {
        match self {
            Tok::Int(n) => n.to_string(),
            Tok::Float(f) => f.to_string(),
            Tok::Name(n) => format!("%{n}"),
            Tok::History(Some(n)) => format!("${n}"),
            Tok::History(None) => "$".into(),
            Tok::Op(o) | Tok::Word(o) => o.clone(),
        }
    }
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit() {
            let start = i;
            if ch == '0' && c.get(i + 1).is_some_and(|x| matches!(x, 'x' | 'X')) {
                i += 2;
                while i < c.len() && c[i].is_ascii_hexdigit() {
                    i += 1;
                }
                let t: String = c[start + 2..i].iter().collect();
                out.push(Tok::Int(
                    u64::from_str_radix(&t, 16).map_err(|_| "a bad hex number")? as i64,
                ));
            } else {
                while i < c.len()
                    && (c[i].is_ascii_digit() || c[i] == '.' || matches!(c[i], 'e' | 'E'))
                {
                    i += 1;
                }
                let t: String = c[start..i].iter().collect();
                if t.contains(['.', 'e', 'E']) {
                    out.push(Tok::Float(
                        t.parse().map_err(|_| format!("a bad number `{t}`"))?,
                    ));
                } else {
                    out.push(Tok::Int(
                        t.parse::<u64>()
                            .map_err(|_| format!("a bad number `{t}`"))?
                            as i64,
                    ));
                }
            }
        } else if ch == '%'
            && matches!(
                out.last(),
                Some(Tok::Int(_) | Tok::Float(_) | Tok::Name(_) | Tok::History(_))
            )
            || ch == '%' && matches!(out.last(), Some(Tok::Op(o)) if o == ")")
        {
            // after a value, `%` is the remainder operator; at the start of an operand it begins a name
            out.push(Tok::Op("%".into()));
            i += 1;
        } else if ch == '%' || ch == '$' {
            let start = i + 1;
            i += 1;
            while i < c.len() && (c[i].is_alphanumeric() || matches!(c[i], '_' | '.' | '#')) {
                i += 1;
            }
            let t: String = c[start..i].iter().collect();
            if ch == '%' {
                if t.is_empty() {
                    return Err("`%` needs a name".into());
                }
                out.push(Tok::Name(t));
            } else if t.is_empty() {
                out.push(Tok::History(None));
            } else {
                out.push(Tok::History(Some(
                    t.parse()
                        .map_err(|_| format!("`${t}` is not a history number"))?,
                )));
            }
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Word(c[start..i].iter().collect()));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            if matches!(
                two.as_str(),
                "==" | "!=" | "<=" | ">=" | "&&" | "||" | "<<" | ">>"
            ) {
                out.push(Tok::Op(two));
                i += 2;
            } else if "+-*/%&|^~!<>()".contains(ch) {
                out.push(Tok::Op(ch.to_string()));
                i += 1;
            } else {
                return Err(format!("unexpected `{ch}`"));
            }
        }
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: Vec<Tok>,
    at: usize,
    scope: &'a Scope<'a>,
}

fn prec(op: &str) -> Option<u8> {
    Some(match op {
        "||" => 1,
        "&&" => 2,
        "|" => 3,
        "^" => 4,
        "&" => 5,
        "==" | "!=" => 6,
        "<" | "<=" | ">" | ">=" => 7,
        "<<" | ">>" => 8,
        "+" | "-" => 9,
        "*" | "/" | "%" => 10,
        _ => return None,
    })
}

impl Parser<'_> {
    fn peek_op(&self) -> Option<&str> {
        match self.tokens.get(self.at) {
            Some(Tok::Op(o)) => Some(o),
            _ => None,
        }
    }

    /// The value and, for a pointer cast `(T*)x`, the type behind it (what a following `*` reads).
    fn binary(&mut self, min: u8) -> Result<(Value, Option<Ty>), String> {
        let (mut left, mut hint) = self.unary()?;
        while let Some(op) = self.peek_op().map(str::to_owned) {
            let Some(p) = prec(&op) else { break };
            if p < min {
                break;
            }
            self.at += 1;
            let (right, _) = self.binary(p + 1)?;
            left = apply(&op, &left, &right)?;
            hint = None;
        }
        Ok((left, hint))
    }

    fn unary(&mut self) -> Result<(Value, Option<Ty>), String> {
        let Some(tok) = self.tokens.get(self.at).cloned() else {
            return Err("the expression ends too early".into());
        };
        self.at += 1;
        match tok {
            Tok::Int(n) => Ok((Value::Int(n), None)),
            Tok::Float(f) => Ok((Value::Float(f), None)),
            Tok::Name(n) => (self.scope.lookup)(&n)
                .map(|v| (v, None))
                .ok_or_else(|| format!("no value named `%{n}` in this frame")),
            Tok::History(n) => {
                let h = self.scope.history;
                let idx = match n {
                    Some(n) => n.checked_sub(1),
                    None => h.len().checked_sub(1),
                };
                idx.and_then(|i| h.get(i))
                    .cloned()
                    .map(|v| (v, None))
                    .ok_or_else(|| "no such value in the history".to_owned())
            }
            Tok::Word(w) => (self.scope.lookup)(&w)
                .map(|v| (v, None))
                .ok_or_else(|| format!("unknown variable `{w}` in this frame")),
            Tok::Op(o) => match o.as_str() {
                "-" => {
                    let (v, _) = self.unary()?;
                    Ok((
                        match v {
                            Value::Int(n) => Value::Int(n.wrapping_neg()),
                            Value::Float(f) => Value::Float(-f),
                            _ => return Err("only numbers can be negated".into()),
                        },
                        None,
                    ))
                }
                "!" => {
                    let (v, _) = self.unary()?;
                    Ok((Value::Int(!truthy(&v)? as i64), None))
                }
                "~" => {
                    let (v, _) = self.unary()?;
                    Ok((Value::Int(!as_int(&v)?), None))
                }
                "*" => {
                    let (v, hint) = self.unary()?;
                    let ty = hint.unwrap_or(Ty::I64);
                    let bytes = memory::read(as_int(&v)? as u64 as usize, ty.size())?;
                    Ok((ty.from_bytes(&bytes), None))
                }
                "(" => {
                    // a cast `(T)` or `(T*)`, or a parenthesised expression
                    if let (Some(Tok::Word(w)), true) = (self.tokens.get(self.at).cloned(), true) {
                        if let Some(ty) = Ty::parse(&w) {
                            let mut j = self.at + 1;
                            let pointer =
                                matches!(self.tokens.get(j), Some(Tok::Op(o)) if o == "*");
                            if pointer {
                                j += 1;
                            }
                            if matches!(self.tokens.get(j), Some(Tok::Op(o)) if o == ")") {
                                self.at = j + 1;
                                let (v, _) = self.unary()?;
                                return Ok(if pointer {
                                    (v, Some(ty))
                                } else {
                                    (ty.cast(&v)?, None)
                                });
                            }
                        }
                    }
                    let (v, hint) = self.binary(0)?;
                    if self.peek_op() != Some(")") {
                        return Err("a `(` is not closed".into());
                    }
                    self.at += 1;
                    Ok((v, hint))
                }
                other => Err(format!("unexpected `{other}`")),
            },
        }
    }
}

pub fn truthy(v: &Value) -> Result<bool, String> {
    match v {
        Value::Int(n) => Ok(*n != 0),
        Value::Float(f) => Ok(*f != 0.0),
        _ => Err("a condition is a number".into()),
    }
}

fn as_int(v: &Value) -> Result<i64, String> {
    match v {
        Value::Int(n) => Ok(*n),
        Value::Float(f) => Ok(*f as i64),
        _ => Err("expected an integer".into()),
    }
}

fn apply(op: &str, a: &Value, b: &Value) -> Result<Value, String> {
    if let (Value::Int(x), Value::Int(y)) = (a, b) {
        let (x, y) = (*x, *y);
        return Ok(Value::Int(match op {
            "+" => x.wrapping_add(y),
            "-" => x.wrapping_sub(y),
            "*" => x.wrapping_mul(y),
            "/" => x.checked_div(y).ok_or("division by zero")?,
            "%" => x.checked_rem(y).ok_or("division by zero")?,
            "&" => x & y,
            "|" => x | y,
            "^" => x ^ y,
            "<<" => x.wrapping_shl(y as u32),
            ">>" => x.wrapping_shr(y as u32),
            "==" => (x == y) as i64,
            "!=" => (x != y) as i64,
            "<" => (x < y) as i64,
            "<=" => (x <= y) as i64,
            ">" => (x > y) as i64,
            ">=" => (x >= y) as i64,
            "&&" => (x != 0 && y != 0) as i64,
            "||" => (x != 0 || y != 0) as i64,
            _ => return Err(format!("unknown operator `{op}`")),
        }));
    }
    let (x, y) = match (a, b) {
        (Value::Int(x), Value::Float(y)) => (*x as f64, *y),
        (Value::Float(x), Value::Int(y)) => (*x, *y as f64),
        (Value::Float(x), Value::Float(y)) => (*x, *y),
        _ => return Err("operands must be numbers".into()),
    };
    Ok(match op {
        "+" => Value::Float(x + y),
        "-" => Value::Float(x - y),
        "*" => Value::Float(x * y),
        "/" => Value::Float(x / y),
        "==" => Value::Int((x == y) as i64),
        "!=" => Value::Int((x != y) as i64),
        "<" => Value::Int((x < y) as i64),
        "<=" => Value::Int((x <= y) as i64),
        ">" => Value::Int((x > y) as i64),
        ">=" => Value::Int((x >= y) as i64),
        "&&" => Value::Int((x != 0.0 && y != 0.0) as i64),
        "||" => Value::Int((x != 0.0 || y != 0.0) as i64),
        _ => return Err(format!("`{op}` is not defined on floats")),
    })
}
