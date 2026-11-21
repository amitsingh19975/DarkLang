//! Disjoint-set (union-find) forest over dense `u32` ids.

/// Disjoint-set forest supporting both immutable lookups and path-compressing lookups.
#[derive(Debug, Clone, Default)]
pub struct UnionFind {
    parent: Vec<u32>,
}

impl UnionFind {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            parent: Vec::with_capacity(capacity),
        }
    }

    /// Creates `len` singleton sets numbered `0..len`.
    pub fn with_len(len: usize) -> Self {
        Self {
            parent: (0..len as u32).collect(),
        }
    }

    /// Creates a new singleton set and returns its id.
    #[inline]
    pub fn make_set(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    pub fn clear(&mut self) {
        self.parent.clear();
    }

    pub fn reserve(&mut self, additional: usize) {
        self.parent.reserve(additional);
    }

    /// Returns the canonical root of `id` without modifying the forest.
    #[inline]
    pub fn find(&self, mut id: u32) -> u32 {
        while self.parent[id as usize] != id {
            id = self.parent[id as usize];
        }
        id
    }

    /// Returns the canonical root of `id`, applying path halving along the way.
    #[inline]
    pub fn find_mut(&mut self, mut id: u32) -> u32 {
        while self.parent[id as usize] != id {
            let p = self.parent[id as usize];
            let gp = self.parent[p as usize];
            self.parent[id as usize] = gp;
            id = gp;
        }
        id
    }

    /// Merges `from`'s set into `to`'s set, making `find(to)` the representative.
    /// Returns the resulting root.
    #[inline]
    pub fn union_into(&mut self, from: u32, to: u32) -> u32 {
        let root_from = self.find_mut(from);
        let root_to = self.find_mut(to);
        if root_from != root_to {
            self.parent[root_from as usize] = root_to;
        }
        root_to
    }

    /// Returns true if `a` and `b` belong to the same set.
    #[inline]
    pub fn same(&self, a: u32, b: u32) -> bool {
        self.find(a) == self.find(b)
    }

    /// Returns true if `id` is currently a canonical root.
    #[inline]
    pub fn is_root(&self, id: u32) -> bool {
        self.parent[id as usize] == id
    }

    /// Raw parent slice for inspection or serialization.
    #[inline]
    pub fn parents(&self) -> &[u32] {
        &self.parent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_and_find() {
        let mut uf = UnionFind::new();
        let a = uf.make_set();
        let b = uf.make_set();
        let c = uf.make_set();
        assert_eq!(uf.len(), 3);
        assert!(!uf.same(a, b));

        assert_eq!(uf.union_into(b, a), a);
        assert!(uf.same(a, b));
        assert!(uf.is_root(a));
        assert!(!uf.is_root(b));

        assert_eq!(uf.union_into(c, b), a);
        assert_eq!(uf.find(c), a);
        assert_eq!(uf.find_mut(c), a);
        assert_eq!(uf.parents()[c as usize], a);
    }
}
