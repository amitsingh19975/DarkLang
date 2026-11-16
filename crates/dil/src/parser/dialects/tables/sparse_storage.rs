//! The storage of `sparse_tensor`: what the encoding of a tensor type says (`#sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>`)
//! and the position, coordinate and value arrays that result, for any rank, any dimension-to-level map made of dimensions, `floordiv` and `mod`, and the level
//! formats `dense`, `compressed`, `loose_compressed`, `singleton` and `structured[n, m]` (n out of m), with `nonunique` and `nonordered` as properties.
//!
//! A tensor is stored as a tree: level 0 has one node (the root), each node of a level has children in the next, and the nodes of the last level are
//! the positions of the values array. What a level does with the nodes of the one above:
//!
//! * `dense`: every coordinate of the level exists, so a node's children are `size` consecutive positions (`parent * size + coordinate`); nothing is stored.
//! * `compressed`: a node has the coordinates that occur under it, as `positions[parent] .. positions[parent + 1]` of the coordinates array.
//! * `loose_compressed`: the same with the range written as two entries, `positions[2 * parent]` and `positions[2 * parent + 1]`.
//! * `singleton`: a node has one child, with its coordinate at the same position (`coordinates[parent]`): the tail of a COO tensor.
//! * `structured[n, m]`: a node has exactly `n` children, whose coordinates (within the block of `m`) are stored; fewer entries than `n` are filled with
//!   explicit zeros at unused coordinates.
//!
//! Zeros that a dense level (or the filling of a structured one) makes are stored entries like any other: the number of entries is the number of nodes of the
//! last level, not the number of non-zero values. An entry written with the value zero (`assemble`) stays.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Dense,
    Compressed,
    LooseCompressed,
    Singleton,
    Structured { n: u32, m: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub format: Format,
    pub unique: bool,
    pub ordered: bool,
    /// A `singleton` level whose coordinates are an array of their own (`soa`), not part of the interleaved array of a COO region.
    pub soa: bool,
}

impl Level {
    /// Whether the level has a positions array, and a coordinates array.
    pub fn has_positions(&self) -> bool {
        matches!(self.format, Format::Compressed | Format::LooseCompressed)
    }

    pub fn has_coordinates(&self) -> bool {
        !matches!(self.format, Format::Dense)
    }
}

/// The coordinate of a level, from the coordinates of the dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expr {
    Dim(usize),
    FloorDiv(usize, i64),
    Mod(usize, i64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoding {
    pub levels: Vec<Level>,
    /// For each level, its coordinate in terms of the dimensions.
    pub map: Vec<Expr>,
    pub dim_rank: usize,
    pub pos_width: u32,
    pub crd_width: u32,
    /// `dimSlices`: for each dimension the `(offset, size, stride)` of the slice, `None` where it is `?`.
    pub slices: Vec<[Option<i64>; 3]>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn err<T>(text: impl Into<String>) -> Result<T, Error> {
    Err(Error(text.into()))
}

impl Encoding {
    /// A dense tensor of `rank` dimensions.
    pub fn dense(rank: usize) -> Encoding {
        Encoding {
            levels: vec![Level { format: Format::Dense, unique: true, ordered: true, soa: false }; rank],
            map: (0..rank).map(Expr::Dim).collect(),
            dim_rank: rank,
            pos_width: 0,
            crd_width: 0,
            slices: Vec::new(),
        }
    }

    /// Reads the body of the attribute: `{ map = (d0, d1) -> (d0 : dense, d1 : compressed(nonunique)), posWidth = 32 }`, or the older
    /// `{ lvlTypes = [ "dense", "compressed" ], dimToLvl = affine_map<(i, j) -> (j, i)> }`. Spaces do not matter.
    pub fn parse(text: &str) -> Result<Encoding, Error> {
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        let body = text.trim_start_matches('<').trim_end_matches('>');
        let body = body.strip_prefix('{').and_then(|b| b.strip_suffix('}')).ok_or_else(|| Error("an encoding is `{ … }`".into()))?;
        let mut pos_width = 0;
        let mut crd_width = 0;
        let mut slices: Vec<[Option<i64>; 3]> = Vec::new();
        let mut map_text: Option<&str> = None;
        let mut lvl_types: Option<&str> = None;
        let mut dim_to_lvl: Option<&str> = None;
        for entry in split_top(body, ',') {
            let Some((key, value)) = entry.split_once('=') else { continue };
            match key {
                "map" => map_text = Some(value),
                "lvlTypes" => lvl_types = Some(value),
                "dimToLvl" => dim_to_lvl = Some(value),
                "posWidth" => pos_width = value.parse().map_err(|_| Error("posWidth is a number".into()))?,
                "dimSlices" => {
                    let inner = value.strip_prefix('(').and_then(|v| v.strip_suffix(')')).unwrap_or(value);
                    for one in split_top(inner, ',') {
                        let parts: Vec<Option<i64>> = split_top(one.trim_start_matches('(').trim_end_matches(')'), ',').into_iter().map(|n| n.parse().ok()).collect();
                        if let [a, b, c] = parts[..] {
                            slices.push([a, b, c]);
                        }
                    }
                }
                "crdWidth" => crd_width = value.parse().map_err(|_| Error("crdWidth is a number".into()))?,
                _ => {}
            }
        }
        if let Some(map) = map_text {
            // `(d0, d1) -> (d0 : dense, d1 : compressed)`, or with the dimensions in front of the arrow only: `(d0, d1) -> (…)`
            let (dims, lvls) = map.split_once("->").ok_or_else(|| Error("a map is `(dims) -> (levels)`".into()))?;
            let names: Vec<&str> = dims.trim_matches(|c| c == '(' || c == ')').split(',').filter(|s| !s.is_empty()).collect();
            let lvls = lvls.trim_start_matches('(').trim_end_matches(')');
            let mut levels = Vec::new();
            let mut exprs = Vec::new();
            for item in split_top(lvls, ',') {
                let (expr, fmt) = item.rsplit_once(':').ok_or_else(|| Error(format!("`{item}`: a level is `expr : format`")))?;
                levels.push(level_of(fmt)?);
                exprs.push(expr_of(expr, &names)?);
            }
            return Ok(Encoding { levels, map: exprs, dim_rank: names.len(), pos_width, crd_width, slices });
        }
        let types = lvl_types.ok_or_else(|| Error("an encoding has a `map` (or `lvlTypes`)".into()))?;
        let list = types.trim_start_matches('[').trim_end_matches(']');
        let levels: Vec<Level> = split_top(list, ',').into_iter().map(|t| level_of(t.trim_matches('"'))).collect::<Result<_, _>>()?;
        let rank = levels.len();
        let map: Vec<Expr> = match dim_to_lvl {
            None => (0..rank).map(Expr::Dim).collect(),
            Some(m) => {
                let m = m.trim_start_matches("affine_map<").trim_end_matches('>');
                let (dims, lvls) = m.split_once("->").ok_or_else(|| Error("dimToLvl is an affine map".into()))?;
                let names: Vec<&str> = dims.trim_matches(|c| c == '(' || c == ')').split(',').filter(|s| !s.is_empty()).collect();
                let lvls = lvls.trim_start_matches('(').trim_end_matches(')');
                split_top(lvls, ',').into_iter().map(|e| expr_of(e, &names)).collect::<Result<_, _>>()?
            }
        };
        let dim_rank = match dim_to_lvl {
            Some(_) => {
                let mut seen = 0;
                for e in &map {
                    let (Expr::Dim(i) | Expr::FloorDiv(i, _) | Expr::Mod(i, _)) = *e;
                    seen = seen.max(i + 1);
                }
                seen
            }
            None => rank,
        };
        Ok(Encoding { levels, map, dim_rank, pos_width, crd_width, slices })
    }

    /// Whether every level is dense: the tensor has no sparse storage.
    pub fn is_dense(&self) -> bool {
        self.levels.iter().all(|l| l.format == Format::Dense)
    }

    /// The sizes of the levels, from the sizes of the dimensions.
    pub fn level_sizes(&self, dims: &[i64]) -> Vec<i64> {
        self.map
            .iter()
            .zip(&self.levels)
            .map(|(e, l)| match (*e, l.format) {
                (Expr::Dim(i), _) => dims[i],
                (Expr::FloorDiv(i, c), _) => (dims[i] + c - 1) / c,
                (Expr::Mod(_, c), _) => c,
            })
            .collect()
    }

    /// The coordinates of the levels of the element at `dim_coords`.
    pub fn to_level(&self, dim_coords: &[i64]) -> Vec<i64> {
        self.map
            .iter()
            .map(|e| match *e {
                Expr::Dim(i) => dim_coords[i],
                Expr::FloorDiv(i, c) => dim_coords[i].div_euclid(c),
                Expr::Mod(i, c) => dim_coords[i].rem_euclid(c),
            })
            .collect()
    }

    /// The coordinates of the dimensions of the element at `lvl_coords`: a dimension is a level of its own, or a block (`floordiv`) and an offset (`mod`).
    pub fn to_dim(&self, lvl_coords: &[i64]) -> Option<Vec<i64>> {
        let mut dim = vec![None::<i64>; self.dim_rank];
        let mut block: Vec<Option<(i64, i64)>> = vec![None; self.dim_rank];
        let mut offset: Vec<Option<i64>> = vec![None; self.dim_rank];
        for (e, &c) in self.map.iter().zip(lvl_coords) {
            match *e {
                Expr::Dim(i) => dim[i] = Some(c),
                Expr::FloorDiv(i, k) => block[i] = Some((c, k)),
                Expr::Mod(i, _) => offset[i] = Some(c),
            }
        }
        (0..self.dim_rank)
            .map(|i| match (dim[i], block[i], offset[i]) {
                (Some(d), _, _) => Some(d),
                (None, Some((q, k)), Some(r)) => Some(q * k + r),
                _ => None,
            })
            .collect()
    }

    /// The levels of the trailing run that stores its coordinates as one array of structures: a `compressed(nonunique)` level and the `singleton`s after it
    /// (not `soa`), as `(start, width)`, which is how MLIR's `assemble` and `disassemble` take a COO region.
    pub fn interleaved(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut l = 0;
        while l < self.levels.len() {
            let lvl = self.levels[l];
            if lvl.format == Format::Compressed && !lvl.unique {
                let mut width = 1;
                while self.levels.get(l + width).is_some_and(|n| n.format == Format::Singleton && !n.soa) {
                    width += 1;
                }
                if width > 1 {
                    out.push((l, width));
                    l += width;
                    continue;
                }
            }
            l += 1;
        }
        out
    }

    /// The arrays a storage of this encoding has, in the order `assemble` takes and `disassemble` gives them: for each level its positions (a compressed
    /// level) then its coordinates (every level but a dense one; one array for the levels of a COO region).
    pub fn level_arrays(&self) -> Vec<LevelArray> {
        let runs = self.interleaved();
        let mut out = Vec::new();
        let mut l = 0;
        while l < self.levels.len() {
            let lvl = self.levels[l];
            if lvl.has_positions() {
                out.push(LevelArray::Positions(l));
            }
            if let Some(&(start, width)) = runs.iter().find(|r| r.0 == l) {
                out.push(LevelArray::Interleaved { start, width });
                l += width;
                continue;
            }
            if lvl.has_coordinates() {
                out.push(LevelArray::Coordinates(l));
            }
            l += 1;
        }
        out
    }
}

/// One array of a storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelArray {
    Positions(usize),
    Coordinates(usize),
    /// The coordinates of `width` levels from `start`, `width` to an entry.
    Interleaved { start: usize, width: usize },
}

fn split_top(text: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    let bytes = text.as_bytes();
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' | '<' => depth += 1,
            // the arrow of a map is not a closing bracket
            '>' if i > 0 && bytes[i - 1] == b'-' => {}
            ')' | ']' | '}' | '>' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&text[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

fn level_of(text: &str) -> Result<Level, Error> {
    let (name, props) = match text.split_once('(') {
        Some((n, p)) => (n, p.trim_end_matches(')')),
        None => (text, ""),
    };
    let (mut unique, mut ordered, mut soa) = (true, true, false);
    for p in props.split(',').filter(|p| !p.is_empty()) {
        match p {
            "nonunique" => unique = false,
            "nonordered" => ordered = false,
            "soa" => soa = true,
            other => return err(format!("`{other}` is not a level property (`nonunique`, `nonordered`, `soa`)")),
        }
    }
    let format = match name {
        "dense" => Format::Dense,
        "compressed" => Format::Compressed,
        "loose_compressed" => Format::LooseCompressed,
        "singleton" => Format::Singleton,
        n if n.starts_with("structured[") || n.starts_with("block") => {
            // `structured[2, 4]` / `block2_4`
            let digits: Vec<u32> = n.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
            match digits.as_slice() {
                [a, b] => Format::Structured { n: *a, m: *b },
                _ => return err(format!("`{n}`: structured[n, m] has two numbers")),
            }
        }
        other => return err(format!("`{other}` is not a level format")),
    };
    Ok(Level { format, unique, ordered, soa })
}

/// `d0`, `d1 floordiv 4`, `d1 mod 4`.
fn expr_of(text: &str, dims: &[&str]) -> Result<Expr, Error> {
    let find = |name: &str| dims.iter().position(|d| *d == name).ok_or_else(|| Error(format!("`{name}` is not a dimension of the map")));
    if let Some((d, c)) = text.split_once("floordiv") {
        return Ok(Expr::FloorDiv(find(d)?, c.parse().map_err(|_| Error("floordiv by a number".into()))?));
    }
    if let Some((d, c)) = text.split_once("mod") {
        return Ok(Expr::Mod(find(d)?, c.parse().map_err(|_| Error("mod by a number".into()))?));
    }
    Ok(Expr::Dim(find(text)?))
}

/// A sparse tensor, stored, in Rust: the model the generated code is tested against. `V` is the element: a float or an integer.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub struct Storage<V> {
    pub encoding: Encoding,
    pub dim_sizes: Vec<i64>,
    /// Per level: its positions (empty for a level that has none).
    pub positions: Vec<Vec<i64>>,
    pub coordinates: Vec<Vec<i64>>,
    pub values: Vec<V>,
}

#[cfg(test)]
impl<V: Clone + PartialEq> Storage<V> {
    pub fn lvl_sizes(&self) -> Vec<i64> {
        self.encoding.level_sizes(&self.dim_sizes)
    }

    /// The number of entries stored.
    pub fn entries(&self) -> usize {
        self.values.len()
    }

    /// The tensor given as a dense array in row-major order of the dimensions; `zero` is the value of an absent element.
    pub fn pack(enc: &Encoding, dims: &[i64], dense: &[V], zero: &V) -> Result<Storage<V>, Error> {
        if dims.len() != enc.dim_rank {
            return err(format!("the encoding has {} dimensions, the tensor {}", enc.dim_rank, dims.len()));
        }
        let total: i64 = dims.iter().product();
        if total as usize != dense.len() {
            return err("the elements do not fill the shape");
        }
        // the elements that are not zero, with their level coordinates, in level order
        let mut entries: Vec<(Vec<i64>, V)> = Vec::new();
        let mut at = vec![0i64; dims.len()];
        for v in dense {
            if v != zero {
                entries.push((enc.to_level(&at), v.clone()));
            }
            for d in (0..dims.len()).rev() {
                at[d] += 1;
                if at[d] < dims[d] {
                    break;
                }
                at[d] = 0;
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let lvl_sizes = enc.level_sizes(dims);
        let mut st = Storage {
            encoding: enc.clone(),
            dim_sizes: dims.to_vec(),
            positions: vec![Vec::new(); enc.levels.len()],
            coordinates: vec![Vec::new(); enc.levels.len()],
            values: Vec::new(),
        };
        // the positions arrays start with the first segment's beginning
        for (l, lvl) in enc.levels.iter().enumerate() {
            if lvl.format == Format::Compressed {
                st.positions[l].push(0);
            }
        }
        let mut next = vec![0i64; enc.levels.len()];
        st.build(0, 0, &entries, &lvl_sizes, zero, &mut next)?;
        Ok(st)
    }

    fn build(&mut self, l: usize, parent: i64, entries: &[(Vec<i64>, V)], sizes: &[i64], zero: &V, next: &mut [i64]) -> Result<(), Error> {
        let _ = parent;
        if l == self.encoding.levels.len() {
            match entries {
                [] => self.values.push(zero.clone()),
                [(_, v)] => self.values.push(v.clone()),
                // duplicates (a `nonunique` level at the end): the last one stays
                many => self.values.push(many[many.len() - 1].1.clone()),
            }
            return Ok(());
        }
        let level = self.encoding.levels[l];
        match level.format {
            Format::Dense => {
                let mut from = 0;
                for c in 0..sizes[l] {
                    let to = from + entries[from..].iter().take_while(|e| e.0[l] == c).count();
                    self.build(l + 1, parent * sizes[l] + c, &entries[from..to], sizes, zero, next)?;
                    from = to;
                }
            }
            Format::Compressed | Format::LooseCompressed => {
                let mut groups: Vec<&[(Vec<i64>, V)]> = Vec::new();
                let mut from = 0;
                while from < entries.len() {
                    let c = entries[from].0[l];
                    let mut to = from + entries[from..].iter().take_while(|e| e.0[l] == c).count();
                    if !level.unique {
                        to = from + 1;
                    }
                    groups.push(&entries[from..to]);
                    from = to;
                }
                let begin = self.coordinates[l].len() as i64;
                for g in &groups {
                    self.coordinates[l].push(g[0].0[l]);
                }
                let end = self.coordinates[l].len() as i64;
                if level.format == Format::Compressed {
                    self.positions[l].push(end);
                } else {
                    self.positions[l].push(begin);
                    self.positions[l].push(end);
                }
                for g in groups {
                    self.build(l + 1, next[l], g, sizes, zero, next)?;
                    next[l] += 1;
                }
            }
            Format::Singleton => {
                match entries {
                    [] => self.coordinates[l].push(0),
                    many => self.coordinates[l].push(many[0].0[l]),
                }
                self.build(l + 1, parent, entries, sizes, zero, next)?;
            }
            Format::Structured { n, m } => {
                let mut groups: Vec<&[(Vec<i64>, V)]> = Vec::new();
                let mut from = 0;
                while from < entries.len() {
                    let c = entries[from].0[l];
                    let to = from + entries[from..].iter().take_while(|e| e.0[l] == c).count();
                    groups.push(&entries[from..to]);
                    from = to;
                }
                if groups.len() > n as usize {
                    return err(format!("a block of {m} has more than {n} entries"));
                }
                // fewer entries than the block keeps: the unused coordinates, with zeros
                let used: Vec<i64> = groups.iter().map(|g| g[0].0[l]).collect();
                let mut slots: Vec<(i64, Option<&[(Vec<i64>, V)]>)> = groups.iter().map(|g| (g[0].0[l], Some(*g))).collect();
                let mut filler = 0;
                while slots.len() < n as usize {
                    while used.contains(&filler) || slots.iter().any(|s| s.0 == filler) {
                        filler += 1;
                    }
                    slots.push((filler, None));
                }
                slots.sort_by_key(|s| s.0);
                for (c, g) in slots {
                    self.coordinates[l].push(c);
                    self.build(l + 1, next[l], g.unwrap_or(&[]), sizes, zero, next)?;
                    next[l] += 1;
                }
            }
        }
        Ok(())
    }

    /// Every stored entry, in storage order: its coordinates in the levels and its value.
    pub fn each(&self) -> Result<Vec<(Vec<i64>, V)>, Error> {
        let mut out = Vec::new();
        let sizes = self.lvl_sizes();
        let mut coords = Vec::new();
        let mut leaf = 0usize;
        self.walk(0, 0, &sizes, &mut coords, &mut leaf, &mut out)?;
        Ok(out)
    }

    fn walk(&self, l: usize, node: i64, sizes: &[i64], coords: &mut Vec<i64>, leaf: &mut usize, out: &mut Vec<(Vec<i64>, V)>) -> Result<(), Error> {
        if l == self.encoding.levels.len() {
            let v = self.values.get(*leaf).ok_or_else(|| Error("the values array is shorter than the levels need".into()))?;
            out.push((coords.clone(), v.clone()));
            *leaf += 1;
            return Ok(());
        }
        let at = |arr: &Vec<i64>, i: i64| arr.get(i as usize).copied().ok_or_else(|| Error(format!("level {l}: the array is too short")));
        match self.encoding.levels[l].format {
            Format::Dense => {
                for c in 0..sizes[l] {
                    coords.push(c);
                    self.walk(l + 1, node * sizes[l] + c, sizes, coords, leaf, out)?;
                    coords.pop();
                }
            }
            Format::Compressed => {
                let (lo, hi) = (at(&self.positions[l], node)?, at(&self.positions[l], node + 1)?);
                for p in lo..hi {
                    coords.push(at(&self.coordinates[l], p)?);
                    self.walk(l + 1, p, sizes, coords, leaf, out)?;
                    coords.pop();
                }
            }
            Format::LooseCompressed => {
                let (lo, hi) = (at(&self.positions[l], 2 * node)?, at(&self.positions[l], 2 * node + 1)?);
                for p in lo..hi {
                    coords.push(at(&self.coordinates[l], p)?);
                    self.walk(l + 1, p, sizes, coords, leaf, out)?;
                    coords.pop();
                }
            }
            Format::Singleton => {
                coords.push(at(&self.coordinates[l], node)?);
                self.walk(l + 1, node, sizes, coords, leaf, out)?;
                coords.pop();
            }
            Format::Structured { n, .. } => {
                for k in 0..n as i64 {
                    let p = node * n as i64 + k;
                    coords.push(at(&self.coordinates[l], p)?);
                    self.walk(l + 1, p, sizes, coords, leaf, out)?;
                    coords.pop();
                }
            }
        }
        Ok(())
    }

    /// The stored entries as `(dimension coordinates, value)`.
    pub fn each_in_dimensions(&self) -> Result<Vec<(Vec<i64>, V)>, Error> {
        self.each()?
            .into_iter()
            .map(|(lvl, v)| self.encoding.to_dim(&lvl).map(|d| (d, v)).ok_or_else(|| Error("the map does not give every dimension".into())))
            .collect()
    }

    /// The dense array, row-major; `zero` where nothing is stored. An entry of a block that lies outside the tensor (the padding of a block) is dropped.
    pub fn to_dense(&self, zero: &V) -> Result<Vec<V>, Error> {
        let total: i64 = self.dim_sizes.iter().product();
        let mut out = vec![zero.clone(); total as usize];
        for (dim, v) in self.each_in_dimensions()? {
            if dim.iter().zip(&self.dim_sizes).any(|(c, s)| *c < 0 || c >= s) {
                continue;
            }
            let mut at = 0i64;
            for (c, s) in dim.iter().zip(&self.dim_sizes) {
                at = at * s + c;
            }
            out[at as usize] = v;
        }
        Ok(out)
    }

    /// The same tensor stored as `enc`.
    pub fn convert(&self, enc: &Encoding, zero: &V) -> Result<Storage<V>, Error> {
        // the stored entries come across as they are (an explicit zero is still stored) where both are non-dense; the dense array is the way otherwise
        let dense = self.to_dense(zero)?;
        Storage::pack(enc, &self.dim_sizes, &dense, zero)
    }

    /// A storage from its arrays: `arrays` are the positions and coordinates of the levels in the order of [`Encoding::level_arrays`] (the coordinates of a
    /// COO region interleaved, `width` to an entry).
    pub fn assemble(enc: &Encoding, dims: &[i64], arrays: Vec<Vec<i64>>, values: Vec<V>) -> Result<Storage<V>, Error> {
        let wanted = enc.level_arrays();
        if arrays.len() != wanted.len() {
            return err(format!("the encoding has {} level arrays, {} were given", wanted.len(), arrays.len()));
        }
        let mut st = Storage {
            encoding: enc.clone(),
            dim_sizes: dims.to_vec(),
            positions: vec![Vec::new(); enc.levels.len()],
            coordinates: vec![Vec::new(); enc.levels.len()],
            values,
        };
        for (which, a) in wanted.into_iter().zip(arrays) {
            match which {
                LevelArray::Positions(l) => st.positions[l] = a,
                LevelArray::Coordinates(l) => st.coordinates[l] = a,
                LevelArray::Interleaved { start, width } => {
                    for k in 0..width {
                        st.coordinates[start + k] = a.iter().skip(k).step_by(width).copied().collect();
                    }
                }
            }
        }
        // what the levels use: the values array is as long as the entries, and the others keep their used part
        let entries = st.each()?;
        st.values.truncate(entries.len());
        Ok(st)
    }

    /// The level arrays in the order [`Encoding::level_arrays`] gives, trimmed to what the levels use.
    pub fn arrays(&self) -> Vec<Vec<i64>> {
        self.encoding
            .level_arrays()
            .into_iter()
            .map(|which| match which {
                LevelArray::Positions(l) => self.positions[l].clone(),
                LevelArray::Coordinates(l) => self.coordinates[l].clone(),
                LevelArray::Interleaved { start, width } => {
                    let n = self.coordinates[start].len();
                    (0..n).flat_map(|e| (0..width).map(move |k| (e, k))).map(|(e, k)| self.coordinates[start + k].get(e).copied().unwrap_or(0)).collect()
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CSR: &str = "<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>";
    const M: [f64; 12] = [0., 1., 0., 0., 2., 0., 0., 3., 0., 0., 0., 4.];

    #[test]
    fn csr_has_positions_coordinates_and_values() {
        let enc = Encoding::parse(CSR).unwrap();
        let st = Storage::pack(&enc, &[3, 4], &M, &0.0).unwrap();
        assert_eq!(st.positions[1], vec![0, 1, 3, 4]);
        assert_eq!(st.coordinates[1], vec![1, 0, 3, 3]);
        assert_eq!(st.values, vec![1., 2., 3., 4.]);
        assert_eq!(st.entries(), 4);
        assert_eq!(st.to_dense(&0.0).unwrap(), M);
    }

    #[test]
    fn csc_stores_by_column() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }>").unwrap();
        let st = Storage::pack(&enc, &[3, 4], &M, &0.0).unwrap();
        // columns 0..3 hold: [row 1], [row 0], [], [rows 1, 2]
        assert_eq!(st.positions[1], vec![0, 1, 2, 2, 4]);
        assert_eq!(st.coordinates[1], vec![1, 0, 1, 2]);
        assert_eq!(st.to_dense(&0.0).unwrap(), M);
    }

    #[test]
    fn dcsr_skips_empty_rows() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 : compressed, d1 : compressed) }>").unwrap();
        let dense = [0., 0., 5., 0., 0., 0., 7., 8.];
        let st = Storage::pack(&enc, &[4, 2], &dense, &0.0).unwrap();
        assert_eq!(st.positions[0], vec![0, 2]);
        assert_eq!(st.coordinates[0], vec![1, 3]);
        assert_eq!(st.positions[1], vec![0, 1, 3]);
        assert_eq!(st.coordinates[1], vec![0, 0, 1]);
        assert_eq!(st.values, vec![5., 7., 8.]);
        assert_eq!(st.to_dense(&0.0).unwrap(), dense);
    }

    #[test]
    fn coo_is_a_nonunique_level_over_a_singleton() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 : compressed(nonunique), d1 : singleton) }>").unwrap();
        let st = Storage::pack(&enc, &[3, 4], &M, &0.0).unwrap();
        assert_eq!(st.positions[0], vec![0, 4]);
        assert_eq!(st.coordinates[0], vec![0, 1, 1, 2]);
        assert_eq!(st.coordinates[1], vec![1, 0, 3, 3]);
        assert_eq!(st.values, vec![1., 2., 3., 4.]);
        assert_eq!(st.to_dense(&0.0).unwrap(), M);
    }

    #[test]
    fn a_dense_last_level_stores_its_zeros() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 : compressed, d1 : dense) }>").unwrap();
        let st = Storage::pack(&enc, &[3, 4], &M, &0.0).unwrap();
        assert_eq!(st.coordinates[0], vec![0, 1, 2]);
        assert_eq!(st.values.len(), 12);
        assert_eq!(st.entries(), 12);
    }

    #[test]
    fn loose_compressed_has_two_positions_per_row() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 : dense, d1 : loose_compressed) }>").unwrap();
        let st = Storage::pack(&enc, &[3, 4], &M, &0.0).unwrap();
        assert_eq!(st.positions[1], vec![0, 1, 1, 3, 3, 4]);
        assert_eq!(st.to_dense(&0.0).unwrap(), M);
    }

    #[test]
    fn two_out_of_four_pads_with_zeros() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 : dense, d1 floordiv 4 : dense, d1 mod 4 : structured[2, 4]) }>").unwrap();
        // one row of 8: [0 1 0 3 | 5 0 0 0]
        let dense = [0., 1., 0., 3., 5., 0., 0., 0.];
        let st = Storage::pack(&enc, &[1, 8], &dense, &0.0).unwrap();
        assert_eq!(st.coordinates[2], vec![1, 3, 0, 1]);
        assert_eq!(st.values, vec![1., 3., 5., 0.]);
        assert_eq!(st.to_dense(&0.0).unwrap(), dense);
    }

    #[test]
    fn blocked_levels_split_a_dimension() {
        let enc = Encoding::parse("<{ map = (d0, d1) -> (d0 floordiv 2 : dense, d1 floordiv 2 : compressed, d0 mod 2 : dense, d1 mod 2 : dense) }>").unwrap();
        let dense = [1., 0., 0., 0., 0., 0., 0., 2., 0., 0., 0., 0., 3., 0., 0., 0.];
        let st = Storage::pack(&enc, &[4, 4], &dense, &0.0).unwrap();
        // block row 0 has the blocks at block columns 0 and 1, block row 1 the one at block column 0
        assert_eq!(st.positions[1], vec![0, 2, 3]);
        assert_eq!(st.coordinates[1], vec![0, 1, 0]);
        assert_eq!(st.values.len(), 12);
        assert_eq!(st.to_dense(&0.0).unwrap(), dense);
    }

    #[test]
    fn the_older_spelling_works() {
        let enc = Encoding::parse("<{ lvlTypes = [ \"dense\", \"compressed\" ], dimToLvl = affine_map<(i, j) -> (j, i)>, posWidth = 32 }>").unwrap();
        assert_eq!(enc.map, vec![Expr::Dim(1), Expr::Dim(0)]);
        assert_eq!(enc.pos_width, 32);
    }

    #[test]
    fn assemble_and_back() {
        let enc = Encoding::parse(CSR).unwrap();
        let st = Storage::assemble(&enc, &[3, 4], vec![vec![0, 1, 3, 4], vec![1, 0, 3, 3]], vec![1., 2., 3., 4.]).unwrap();
        assert_eq!(st.to_dense(&0.0).unwrap(), M);
        assert_eq!(st.arrays(), vec![vec![0, 1, 3, 4], vec![1, 0, 3, 3]]);
        // an explicit zero stays
        let z = Storage::assemble(&enc, &[3, 4], vec![vec![0, 1, 1, 1], vec![2]], vec![0.0]).unwrap();
        assert_eq!(z.entries(), 1);
    }

    #[test]
    fn convert_between_formats() {
        let csr = Encoding::parse(CSR).unwrap();
        let csc = Encoding::parse("<{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }>").unwrap();
        let a = Storage::pack(&csr, &[3, 4], &M, &0.0).unwrap();
        let b = a.convert(&csc, &0.0).unwrap();
        assert_eq!(b.to_dense(&0.0).unwrap(), M);
        assert_eq!(b.values, vec![2., 1., 3., 4.]);
    }
}
