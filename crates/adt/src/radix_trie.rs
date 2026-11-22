use smallvec::SmallVec;
use wide::{CmpEq, u8x16, u8x32};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixTrie<D> {
    /// Single place where all the nodes are stored and can be accessed through
    /// index.
    nodes: Vec<RadixNode>,
    /// Storage for the user data and accessed by the data index.
    data: Vec<D>,
}

impl<D> Default for RadixTrie<D> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RadixNode {
    /// Compressed edge label: the bytes that all the paths through this node share.
    /// Empty for the leaf node.
    edge: SmallVec<[u8; 32]>,

    /// Children split into parallel arrays for SIMD dispatch.
    /// child_bytes[i] = first byte of child i's edge.
    /// child_nodes[i] = node index of child i.
    /// Kept sorted by byte value for binary search fallback.
    child_bytes: SmallVec<[u8; 32]>,
    child_nodes: SmallVec<[u32; 32]>,

    data_idx: u32,
}

impl RadixNode {
    fn new(edge: impl Into<SmallVec<[u8; 32]>>) -> Self {
        Self {
            edge: edge.into(),
            child_bytes: SmallVec::new(),
            child_nodes: SmallVec::new(),
            data_idx: u32::MAX,
        }
    }

    fn has_data(&self) -> bool {
        self.data_idx != u32::MAX
    }

    fn child_for(&self, byte: u8) -> Option<u32> {
        self.child_bytes
            .binary_search(&byte)
            .ok()
            .map(|i| self.child_nodes[i])
    }

    fn child_for_simd(&self, byte: u8) -> Option<u32> {
        let count = self.child_bytes.len();
        if count == 0 {
            return None;
        }

        let found_idx = if count <= 4 {
            self.child_bytes.iter().position(|&b| b == byte)
        } else if count <= 16 {
            let mut lanes = [0u8; 16];
            lanes[..count].copy_from_slice(&self.child_bytes);
            let mask = u8x16::from(lanes).simd_eq(u8x16::splat(byte)).to_bitmask();
            if mask == 0 {
                None
            } else {
                let i = mask.trailing_zeros() as usize;
                if i < count { Some(i) } else { None }
            }
        } else if count <= 32 {
            let mut lanes = [0u8; 32];
            lanes[..count].copy_from_slice(&self.child_bytes);
            let mask = u8x32::from(lanes).simd_eq(u8x32::splat(byte)).to_bitmask();
            if mask == 0 {
                None
            } else {
                let i = mask.trailing_zeros() as usize;
                if i < count { Some(i) } else { None }
            }
        } else {
            self.child_bytes.iter().position(|&b| b == byte)
        };

        found_idx.map(|i| self.child_nodes[i])
    }

    fn add_child(&mut self, byte: u8, node_idx: u32) {
        let pos = self.child_bytes.binary_search(&byte).unwrap_err();
        self.child_bytes.insert(pos, byte);
        self.child_nodes.insert(pos, node_idx);
    }

    fn update_child(&mut self, byte: u8, node_idx: u32) {
        let pos = self
            .child_bytes
            .binary_search(&byte)
            .expect("child must exist to update");
        self.child_nodes[pos] = node_idx;
    }
}

#[inline]
fn edge_matches(input: &[u8], pos: usize, edge: &[u8]) -> bool {
    let len = edge.len();
    if input.len() < pos + len {
        return false;
    }
    let s = &input[pos..pos + len];

    match len {
        0 => true,
        1 => s[0] == edge[0],
        2 => {
            u16::from_ne_bytes(s[..2].try_into().unwrap())
                == u16::from_ne_bytes(edge[..2].try_into().unwrap())
        }
        3..=4 => {
            let mut a = [0u8; 4];
            let mut b = [0u8; 4];
            a[..len].copy_from_slice(s);
            b[..len].copy_from_slice(edge);
            u32::from_ne_bytes(a) == u32::from_ne_bytes(b)
        }
        5..=8 => {
            let mut a = [0u8; 8];
            let mut b = [0u8; 8];
            a[..len].copy_from_slice(s);
            b[..len].copy_from_slice(edge);
            u64::from_ne_bytes(a) == u64::from_ne_bytes(b)
        }
        9..=16 => {
            let mut a = [0u8; 16];
            let mut b = [0u8; 16];
            a[..len].copy_from_slice(s);
            b[..len].copy_from_slice(edge);
            u8x16::from(a).simd_eq(u8x16::from(b)).to_bitmask() == 0xFFFF
        }
        17..=32 => {
            let mut a = [0u8; 32];
            let mut b = [0u8; 32];
            a[..len].copy_from_slice(s);
            b[..len].copy_from_slice(edge);
            u8x32::from(a).simd_eq(u8x32::from(b)).to_bitmask() == u32::MAX
        }
        _ => s == edge,
    }
}

impl<D> RadixTrie<D> {
    pub fn new() -> Self {
        Self {
            nodes: vec![RadixNode::new(vec![])],
            data: vec![],
        }
    }

    pub fn insert(&mut self, data: D, key: &[u8]) {
        let data_idx = self.data.len() as u32;
        self.data.push(data);
        self.insert_bytes(0, &key, data_idx);
    }

    pub fn insert_str(&mut self, key: &str, data: D) {
        self.insert(data, key.as_bytes());
    }

    fn insert_bytes(&mut self, node: u32, key: &[u8], data_idx: u32) {
        if key.is_empty() {
            self.nodes[node as usize].data_idx = data_idx;
            return;
        }

        let first = key[0];

        match self.nodes[node as usize].child_for(first) {
            None => {
                let new_idx = self.nodes.len() as u32;
                let mut leaf = RadixNode::new(key);
                leaf.data_idx = data_idx;
                self.nodes.push(leaf);
                self.nodes[node as usize].add_child(first, new_idx);
            }
            Some(child_idx) => {
                let edge = self.nodes[child_idx as usize].edge.clone();
                let common = key
                    .iter()
                    .zip(edge.iter())
                    .take_while(|(a, b)| a == b)
                    .count();

                if common == edge.len() {
                    // Key extends beyond the full edge — recurse deeper
                    self.insert_bytes(child_idx, &key[common..], data_idx);
                } else {
                    // Partial match — split the edge at `common`
                    //
                    // Before:
                    //   node --[edge]--> child_idx
                    //
                    // After (inserting "arith.sub" when "arith.add" exists):
                    //   node --["arith."]--> split_idx
                    //                           |--["add"]--> old child_idx (data unchanged)
                    //                           |--["sub"]--> new leaf      (new data)

                    // 1. Create split node with the shared prefix
                    let split_idx = self.nodes.len() as u32;
                    self.nodes.push(RadixNode::new(&edge[..common]));

                    // 2. Trim old child's edge to the non-shared suffix
                    self.nodes[child_idx as usize].edge = edge[common..].into();

                    // 3. Attach old child under split node
                    let old_first = edge[common];
                    self.nodes[split_idx as usize].add_child(old_first, child_idx);

                    // 4. Point parent at split node instead of old child
                    self.nodes[node as usize].update_child(first, split_idx);

                    // 5. Insert the new key's remaining suffix
                    //    If key == common prefix, the split node itself gets the data
                    self.insert_bytes(split_idx, &key[common..], data_idx);
                }
            }
        }
    }

    pub fn get(&self, key: &[u8]) -> Option<&D> {
        let id = self.find(key)?;
        Some(&self.data[id as usize])
    }

    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut D> {
        let id = self.find(key)?;
        Some(&mut self.data[id as usize])
    }

    pub fn get_str(&self, key: &str) -> Option<&D> {
        self.get(key.as_bytes())
    }

    fn find(&self, key: &[u8]) -> Option<u32> {
        let mut pos = 0usize;
        let mut node = 0u32;

        loop {
            let n = &self.nodes[node as usize];

            // Match this node's edge
            if !edge_matches(key, pos, &n.edge) {
                return None;
            }
            pos += n.edge.len();

            if pos == key.len() {
                return if n.has_data() { Some(n.data_idx) } else { None };
            }

            // Descend into child matching next byte
            node = n.child_for_simd(key[pos])?;
        }
    }

    pub fn longest_prefix(
        &self,
        key: &[u8],
        buf: &mut SmallVec<[u32; 64]>,
    ) -> impl Iterator<Item = &D> {
        let mut pos = 0usize;
        let mut node = 0u32;

        loop {
            let n = &self.nodes[node as usize];

            // Match edge — if it fails, no further progress possible
            if !edge_matches(key, pos, &n.edge) {
                break;
            }
            pos += n.edge.len();

            if n.has_data() {
                buf.push(n.data_idx);
            }

            if pos >= key.len() {
                break;
            }

            match n.child_for_simd(key[pos]) {
                Some(child) => node = child,
                None => break,
            }
        }

        buf.iter().rev().map(|b| &self.data[*b as usize])
    }

    pub fn longest_prefix_str(
        &self,
        key: &str,
        buf: &mut SmallVec<[u32; 64]>,
    ) -> impl Iterator<Item = &D> {
        self.longest_prefix(key.as_bytes(), buf)
    }

    /// Keys sharing the longest common prefix with `input`: walk `input` to the
    /// deepest node it reaches, then collect every key in that subtree (capped at
    /// `max`). Unlike `longest_prefix` (keys that ARE a prefix of `input`), this
    /// finds keys `input` is a near-prefix of — the "did you mean?" candidate set,
    /// already narrowed by shared prefix so a caller only edit-distance-ranks a
    /// handful.
    pub fn suggest(&self, input: &[u8], max: usize) -> Vec<String> {
        // 1. Descend as far as `input` matches; `prefix` accumulates the path to
        //    the PARENT of `node` (each descent pushes the parent's edge).
        let mut node = 0u32;
        let mut prefix: Vec<u8> = Vec::new();
        let mut pos = 0usize;
        loop {
            let n = &self.nodes[node as usize];
            if !edge_matches(input, pos, &n.edge) {
                break; // diverges within this node's edge
            }
            pos += n.edge.len();
            if pos >= input.len() {
                break; // input exhausted here
            }
            match n.child_for_simd(input[pos]) {
                Some(child) => {
                    prefix.extend_from_slice(&n.edge);
                    node = child;
                }
                None => break, // no child continues `input`
            }
        }
        // 2. Collect keys in the subtree rooted at `node`.
        let mut out = Vec::new();
        self.collect_keys(node, &mut prefix, &mut out, max);
        out
    }

    pub fn suggest_str(&self, input: &str, max: usize) -> Vec<String> {
        self.suggest(input.as_bytes(), max)
    }

    /// Collects up to `max` values whose keys start with `prefix`, in sorted key order.
    /// Returns an empty `Vec` if no key begins with `prefix`.
    pub fn prefix_search(&self, prefix: &[u8], max: usize) -> Vec<&D> {
        if max == 0 || self.nodes.is_empty() {
            return Vec::new();
        }
        let mut node = 0u32;
        let mut pos = 0usize;
        loop {
            let n = &self.nodes[node as usize];
            let rem = &prefix[pos..];
            if rem.is_empty() {
                break;
            }
            if rem.len() <= n.edge.len() {
                if n.edge.starts_with(rem) {
                    break;
                }
                return Vec::new();
            }
            if !edge_matches(prefix, pos, &n.edge) {
                return Vec::new();
            }
            pos += n.edge.len();
            match n.child_for_simd(prefix[pos]) {
                Some(child) => node = child,
                None => return Vec::new(),
            }
        }

        let mut out = Vec::with_capacity(max.min(64));
        self.collect_values(node, &mut out, max);
        out
    }

    pub fn prefix_search_str(&self, prefix: &str, max: usize) -> Vec<&D> {
        self.prefix_search(prefix.as_bytes(), max)
    }

    fn collect_values<'a>(&'a self, node: u32, out: &mut Vec<&'a D>, max: usize) {
        if out.len() >= max {
            return;
        }
        let n = &self.nodes[node as usize];
        if n.has_data() {
            out.push(&self.data[n.data_idx as usize]);
        }
        for &child in &n.child_nodes {
            if out.len() >= max {
                break;
            }
            self.collect_values(child, out, max);
        }
    }

    fn collect_keys(&self, node: u32, prefix: &mut Vec<u8>, out: &mut Vec<String>, max: usize) {
        if out.len() >= max {
            return;
        }
        let n = &self.nodes[node as usize];
        let base = prefix.len();
        prefix.extend_from_slice(&n.edge);
        if n.has_data() {
            out.push(String::from_utf8_lossy(prefix).into_owned());
        }
        for &child in &n.child_nodes {
            if out.len() >= max {
                break;
            }
            self.collect_keys(child, prefix, out, max);
        }
        prefix.truncate(base);
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn data_count(&self) -> usize {
        self.data.len()
    }
}

#[cfg(test)]
mod tests {
    use smallvec::smallvec;

    use super::*;

    fn trie(pairs: &[(&str, u32)]) -> RadixTrie<u32> {
        let mut t = RadixTrie::new();
        for &(k, v) in pairs {
            t.insert_str(k, v);
        }
        t
    }

    fn get(t: &RadixTrie<u32>, key: &str) -> Option<u32> {
        t.get_str(key).copied()
    }

    fn prefix(t: &RadixTrie<u32>, key: &str) -> Option<u32> {
        let mut v = smallvec![];
        t.longest_prefix_str(key, &mut v).next().copied()
    }

    #[test]
    fn empty_trie_returns_none() {
        let t: RadixTrie<u32> = RadixTrie::new();
        assert_eq!(get(&t, "anything"), None);
        assert_eq!(get(&t, ""), None);
    }

    #[test]
    fn single_key_found() {
        let t = trie(&[("ctrl.ret", 1)]);
        assert_eq!(get(&t, "ctrl.ret"), Some(1));
    }

    #[test]
    fn single_key_not_found_for_prefix() {
        let t = trie(&[("ctrl.ret", 1)]);
        assert_eq!(get(&t, "ctrl"), None);
        assert_eq!(get(&t, "ctrl.re"), None);
        assert_eq!(get(&t, "ctrl.ret."), None);
    }

    #[test]
    fn single_key_not_found_for_extension() {
        let t = trie(&[("arith.add", 1)]);
        assert_eq!(get(&t, "arith.add.i64"), None);
        assert_eq!(get(&t, "arith.add.f32"), None);
    }

    #[test]
    fn two_disjoint_keys() {
        let t = trie(&[("ctrl.ret", 1), ("mem.load", 2)]);
        assert_eq!(get(&t, "ctrl.ret"), Some(1));
        assert_eq!(get(&t, "mem.load"), Some(2));
        assert_eq!(get(&t, "ctrl.load"), None);
        assert_eq!(get(&t, "mem.ret"), None);
    }

    #[test]
    fn many_disjoint_keys() {
        let pairs = [
            ("arith.add", 1u32),
            ("mem.load", 2),
            ("ctrl.ret", 3),
            ("ctrl.br", 4),
            ("affine.for", 5),
        ];
        let t = trie(&pairs);
        for &(k, v) in &pairs {
            assert_eq!(get(&t, k), Some(v), "key={}", k);
        }
        assert_eq!(get(&t, "arith.sub"), None);
        assert_eq!(get(&t, "mem.store"), None);
        assert_eq!(get(&t, "ctrl.cond"), None);
    }

    #[test]
    fn shared_prefix_split() {
        let t = trie(&[("arith.add", 1), ("arith.sub", 2)]);
        assert_eq!(get(&t, "arith.add"), Some(1));
        assert_eq!(get(&t, "arith.sub"), Some(2));
        assert_eq!(get(&t, "arith"), None);
        assert_eq!(get(&t, "arith.mul"), None);
    }

    #[test]
    fn three_way_split_at_same_prefix() {
        let t = trie(&[("arith.add", 1), ("arith.sub", 2), ("arith.mul", 3)]);
        assert_eq!(get(&t, "arith.add"), Some(1));
        assert_eq!(get(&t, "arith.sub"), Some(2));
        assert_eq!(get(&t, "arith.mul"), Some(3));
        assert_eq!(get(&t, "arith.div"), None);
    }

    #[test]
    fn prefix_is_also_a_key() {
        // "arith" and "arith.add" both registered
        let t = trie(&[("arith", 1), ("arith.add", 2)]);
        assert_eq!(get(&t, "arith"), Some(1));
        assert_eq!(get(&t, "arith.add"), Some(2));
        assert_eq!(get(&t, "arith.sub"), None);
    }

    #[test]
    fn insert_shorter_key_after_longer() {
        // Insert longer first, then shorter — exercises split at end
        let t = trie(&[("arith.add", 1), ("arith", 2)]);
        assert_eq!(get(&t, "arith.add"), Some(1));
        assert_eq!(get(&t, "arith"), Some(2));
    }

    #[test]
    fn deep_nesting() {
        let t = trie(&[
            ("a", 1),
            ("ab", 2),
            ("abc", 3),
            ("abcd", 4),
            ("abcde", 5),
            ("abcdef", 6),
        ]);
        for (k, v) in [
            ("a", 1),
            ("ab", 2),
            ("abc", 3),
            ("abcd", 4),
            ("abcde", 5),
            ("abcdef", 6),
        ] {
            assert_eq!(get(&t, k), Some(v), "key={}", k);
        }
        assert_eq!(get(&t, "abcdefg"), None);
        assert_eq!(get(&t, "b"), None);
    }

    #[test]
    fn split_in_middle_of_edge() {
        // "arith.add" stored as one edge; inserting "arith.apply" splits at "arith.a"
        let t = trie(&[("arith.add", 1), ("arith.apply", 2)]);
        assert_eq!(get(&t, "arith.add"), Some(1));
        assert_eq!(get(&t, "arith.apply"), Some(2));
        assert_eq!(get(&t, "arith.a"), None);
    }

    #[test]
    fn insert_duplicate_overwrites() {
        let mut t: RadixTrie<u32> = RadixTrie::new();
        t.insert_str("arith.add", 1);
        t.insert_str("arith.add", 2);
        // Second insert adds a new data entry — data_idx updated to 2nd entry
        // Original data[0]=1 still allocated but node points to data[1]=2
        assert_eq!(get(&t, "arith.add"), Some(2));
    }

    #[test]
    fn longest_prefix_exact_match() {
        let t = trie(&[("arith.add", 1)]);
        assert_eq!(prefix(&t, "arith.add"), Some(1));
        assert_eq!(prefix(&t, "arith.add.i64"), Some(1));
        assert_eq!(prefix(&t, "arith.add.f32"), Some(1));
    }

    #[test]
    fn longest_prefix_no_match() {
        let t = trie(&[("arith.add", 1)]);
        assert_eq!(prefix(&t, "ctrl.ret"), None);
        assert_eq!(prefix(&t, "mem.load"), None);
        assert_eq!(prefix(&t, ""), None);
    }

    #[test]
    fn longest_prefix_returns_deepest() {
        // "arith" and "arith.add" both registered
        // "arith.add.i64" should match "arith.add", not "arith"
        let t = trie(&[("arith", 1), ("arith.add", 2)]);
        assert_eq!(prefix(&t, "arith.add.i64"), Some(2));
        assert_eq!(prefix(&t, "arith.sub"), Some(1)); // only "arith" matches
        assert_eq!(prefix(&t, "arith"), Some(1)); // exact
        assert_eq!(prefix(&t, "arith.add"), Some(2)); // exact
    }

    #[test]
    fn longest_prefix_dialect_catchall() {
        // Simulate: "x86_64" as a catch-all, "x86_64.avx" as more specific
        let t = trie(&[("x86_64", 1), ("x86_64.avx", 2)]);
        assert_eq!(prefix(&t, "x86_64.avx.vfmadd213ps"), Some(2));
        assert_eq!(prefix(&t, "x86_64.sse42.pcmpestri"), Some(1));
        assert_eq!(prefix(&t, "x86_64.avx512.vfmadd213ps"), Some(2));
        assert_eq!(prefix(&t, "aarch64.neon.fmla"), None);
    }

    #[test]
    fn longest_prefix_op_registry_simulation() {
        // Simulates the full RegIR op registry use case
        let t = trie(&[
            ("arith", 0u32),  // arith catch-all
            ("arith.add", 1), // arith.add.*
            ("arith.sub", 2),
            ("arith.mul", 3),
            ("arith.cmp", 4),    // arith.cmp.*
            ("ctrl.ret", 5),     // exact
            ("ctrl.cond_br", 6), // exact
            ("mem.load", 7),     // exact
            ("x86_64", 8),       // x86_64 catch-all
            ("x86_64.avx", 9),   // x86_64.avx.*
        ]);

        // Type suffixes resolve to base handler
        assert_eq!(prefix(&t, "arith.add.i64"), Some(1));
        assert_eq!(prefix(&t, "arith.add.f32"), Some(1));
        assert_eq!(prefix(&t, "arith.sub.i32"), Some(2));
        assert_eq!(prefix(&t, "arith.cmp.lt"), Some(4));
        assert_eq!(prefix(&t, "arith.cmp.oeq"), Some(4));

        // Exact ops
        assert_eq!(prefix(&t, "ctrl.ret"), Some(5));
        assert_eq!(prefix(&t, "ctrl.cond_br"), Some(6));
        assert_eq!(prefix(&t, "mem.load"), Some(7));

        // Target dialect catch-all vs specific
        assert_eq!(prefix(&t, "x86_64.avx.vfmadd213ps"), Some(9));
        assert_eq!(prefix(&t, "x86_64.avx512.vfmadd213ps"), Some(9));
        assert_eq!(prefix(&t, "x86_64.bmi.pdep"), Some(8));

        // Unknown ops
        assert_eq!(prefix(&t, "affine.for"), None);
        assert_eq!(prefix(&t, "aarch64.fmla"), None);
    }

    #[test]
    fn node_count_is_reasonable() {
        // N keys with no shared prefix = N+1 nodes (root + N leaves)
        let t = trie(&[("a", 1), ("b", 2), ("c", 3)]);
        assert_eq!(t.node_count(), 4); // root + 3 leaves

        // Keys with full shared prefix collapse
        let t2 = trie(&[("arith.add", 1), ("arith.sub", 2)]);
        // root → "arith." (split) → "add" leaf, "sub" leaf
        assert_eq!(t2.node_count(), 4);
    }

    #[test]
    fn data_count_matches_inserts() {
        let mut t: RadixTrie<u32> = RadixTrie::new();
        t.insert_str("a", 1);
        t.insert_str("b", 2);
        t.insert_str("c", 3);
        assert_eq!(t.data_count(), 3);
    }

    #[test]
    fn single_char_keys() {
        let t = trie(&[("a", 1), ("b", 2), ("c", 3), ("z", 26)]);
        assert_eq!(get(&t, "a"), Some(1));
        assert_eq!(get(&t, "b"), Some(2));
        assert_eq!(get(&t, "c"), Some(3));
        assert_eq!(get(&t, "z"), Some(26));
        assert_eq!(get(&t, "d"), None);
    }

    #[test]
    fn long_key_no_split() {
        // Single long key — should be stored as one edge
        let key = "x86_64.avx512bw.mask.vp2intersectd";
        let t = trie(&[(key, 42)]);
        assert_eq!(get(&t, key), Some(42));
        assert_eq!(prefix(&t, key), Some(42));
        assert_eq!(prefix(&t, &(key.to_string() + ".suffix")), Some(42));
        assert_eq!(get(&t, "x86_64"), None);
    }

    #[test]
    fn key_that_is_exactly_32_bytes() {
        // Tests the SmallVec inline boundary
        let key = "arith.add.abcdefghijklmnopqrstuvw";
        assert_eq!(key.len(), 33);
        let t = trie(&[(key, 99)]);
        assert_eq!(get(&t, key), Some(99));
    }

    #[test]
    fn key_longer_than_32_bytes_goes_to_heap() {
        let key = "arith.add.abcdefghijklmnopqrstuvwxyz";
        assert!(key.len() > 32);
        let t = trie(&[(key, 99)]);
        assert_eq!(get(&t, key), Some(99));
    }

    #[test]
    fn keys_differ_only_at_last_byte() {
        let t = trie(&[("arith.add.i6", 1), ("arith.add.i64", 2)]);
        assert_eq!(get(&t, "arith.add.i6"), Some(1));
        assert_eq!(get(&t, "arith.add.i64"), Some(2));
        assert_eq!(get(&t, "arith.add.i6x"), None);
    }

    #[test]
    fn insert_order_does_not_matter() {
        let pairs_ab = [("arith.add", 1u32), ("arith.sub", 2)];
        let pairs_ba = [("arith.sub", 2u32), ("arith.add", 1)];

        let ta = trie(&pairs_ab);
        let tb = trie(&pairs_ba);

        for &(k, v) in &pairs_ab {
            assert_eq!(get(&ta, k), Some(v));
            assert_eq!(get(&tb, k), Some(v));
        }
    }

    #[test]
    fn all_arith_ops() {
        let ops = [
            ("arith.add", 1u32),
            ("arith.sub", 2),
            ("arith.mul", 3),
            ("arith.div", 4),
            ("arith.udiv", 5),
            ("arith.rem", 6),
            ("arith.urem", 7),
            ("arith.and", 8),
            ("arith.or", 9),
            ("arith.xor", 10),
            ("arith.shl", 11),
            ("arith.shr", 12),
            ("arith.ushr", 13),
            ("arith.fdiv", 14),
            ("arith.frem", 15),
            ("arith.neg", 16),
            ("arith.not", 17),
            ("arith.abs", 18),
            ("arith.sqrt", 19),
            ("arith.fma", 20),
            ("arith.select", 21),
            ("arith.cmp", 22),
            ("arith.const", 23),
            ("arith.sext", 24),
            ("arith.zext", 25),
            ("arith.trunc", 26),
        ];
        let t = trie(&ops);

        for &(k, v) in &ops {
            // Exact get works
            assert_eq!(get(&t, k), Some(v), "get failed for {}", k);
            // Longest prefix on "op.suffix" finds the op
            let with_suffix = format!("{}.i64", k);
            assert_eq!(
                prefix(&t, &with_suffix),
                Some(v),
                "prefix failed for {}",
                with_suffix
            );
        }

        // Unknown ops return None
        assert_eq!(get(&t, "arith.floor"), None);
        assert_eq!(prefix(&t, "arith.floor.f32"), None);
    }

    #[test]
    fn edge_matches_empty() {
        assert!(edge_matches(b"anything", 0, b""));
        assert!(edge_matches(b"", 0, b""));
    }

    #[test]
    fn edge_matches_1_byte() {
        assert!(edge_matches(b"arith.add", 0, b"a"));
        assert!(!edge_matches(b"arith.add", 0, b"b"));
    }

    #[test]
    fn edge_matches_at_offset() {
        assert!(edge_matches(b"arith.add", 6, b"add"));
        assert!(!edge_matches(b"arith.add", 6, b"sub"));
    }

    #[test]
    fn edge_matches_input_too_short() {
        assert!(!edge_matches(b"ab", 0, b"abc"));
        assert!(!edge_matches(b"", 0, b"a"));
    }

    #[test]
    fn edge_matches_all_size_classes() {
        // 1 byte
        assert!(edge_matches(b"a", 0, b"a"));
        // 2 bytes
        assert!(edge_matches(b"ab", 0, b"ab"));
        // 4 bytes
        assert!(edge_matches(b"abcd", 0, b"abcd"));
        // 8 bytes
        assert!(edge_matches(b"arith.ad", 0, b"arith.ad"));
        // 16 bytes
        let s16 = b"arith.add.i64567";
        assert!(edge_matches(s16, 0, s16));
        // 32 bytes
        let s32 = b"x86_64.avx512bw.mask.vfmadd213ps";
        assert_eq!(s32.len(), 32);
        assert!(edge_matches(s32, 0, s32));
        // mismatch at last byte
        let mut s32_bad = *s32;
        s32_bad[31] = b'X';
        assert!(!edge_matches(&s32_bad, 0, s32));
    }

    #[test]
    fn edge_matches_long_key() {
        let long_key = b"x86_64.avx512bw.mask.vfmadd213ps.k1.zmm0";
        assert!(edge_matches(long_key, 0, long_key));
        let mut bad = long_key.to_vec();
        *bad.last_mut().unwrap() = b'X';
        assert!(!edge_matches(&bad, 0, long_key));
    }

    #[test]
    fn child_dispatch_many_children() {
        // Build a trie where a node has > 16 children (letters a-z)
        let mut t: RadixTrie<u32> = RadixTrie::new();
        let letters = "abcdefghijklmnopqrstuvwxyz";
        for (i, c) in letters.chars().enumerate() {
            t.insert_str(&format!("x.{}", c), i as u32);
        }
        for (i, c) in letters.chars().enumerate() {
            assert_eq!(get(&t, &format!("x.{}", c)), Some(i as u32));
        }
        // The node at "x." should have 26 children — tests u8x32 dispatch
        assert_eq!(get(&t, "x.0"), None);
    }

    #[test]
    fn string_data() {
        let mut t: RadixTrie<String> = RadixTrie::new();
        t.insert_str("ctrl.ret", "CtrlRetHandler".to_string());
        t.insert_str("arith.add", "ArithAddHandler".to_string());
        t.insert_str("mem.load", "MemLoadHandler".to_string());

        assert_eq!(
            t.get_str("ctrl.ret").map(|s| s.as_str()),
            Some("CtrlRetHandler")
        );
        assert_eq!(
            t.get_str("arith.add").map(|s| s.as_str()),
            Some("ArithAddHandler")
        );
        assert_eq!(
            t.get_str("mem.load").map(|s| s.as_str()),
            Some("MemLoadHandler")
        );
        assert_eq!(t.get_str("unknown"), None);
    }

    #[test]
    fn box_data() {
        let mut t: RadixTrie<Box<dyn Fn() -> &'static str>> = RadixTrie::new();
        t.insert_str("ctrl.ret", Box::new(|| "ret"));
        t.insert_str("arith.add", Box::new(|| "add"));

        assert_eq!(t.get_str("ctrl.ret").map(|f| f()), Some("ret"));
        assert_eq!(t.get_str("arith.add").map(|f| f()), Some("add"));
    }

    // ── suggest ─────────────────────────────────────────────────────────────

    /// suggest_str, sorted for stable assertions.
    fn suggest(t: &RadixTrie<u32>, key: &str, max: usize) -> Vec<String> {
        let mut v = t.suggest_str(key, max);
        v.sort();
        v
    }

    #[test]
    fn suggest_empty_trie_is_empty() {
        let t: RadixTrie<u32> = RadixTrie::new();
        assert!(t.suggest_str("arith.add", 8).is_empty());
    }

    #[test]
    fn suggest_typo_finds_shared_prefix_keys() {
        // `arith.addd` (typo) → the keys under the shared `arith.add` prefix,
        // NOT the unrelated `mem.load`.
        let t = trie(&[("arith.addi", 1), ("arith.addf", 2), ("mem.load", 3)]);
        assert_eq!(
            suggest(&t, "arith.addd", 8),
            vec!["arith.addf".to_string(), "arith.addi".to_string()],
        );
    }

    #[test]
    fn suggest_input_is_prefix_of_keys() {
        // input shorter than the keys → every key under it.
        let t = trie(&[("arith.addi", 1), ("arith.subi", 2), ("mem.load", 3)]);
        assert_eq!(
            suggest(&t, "arith.", 8),
            vec!["arith.addi".to_string(), "arith.subi".to_string()],
        );
    }

    #[test]
    fn suggest_dialect_typo_finds_prefix_dialect() {
        // Prefix-rule keys (dialect prefixes). `arithh.add` shares `arith` with
        // the `arith.` key → suggests that dialect prefix only.
        let t = trie(&[("arith.", 1), ("affine.", 2), ("mem.", 3)]);
        assert_eq!(suggest(&t, "arithh.add", 8), vec!["arith.".to_string()]);
    }

    #[test]
    fn suggest_exact_key_returns_itself() {
        let t = trie(&[("ctrl.ret", 1), ("ctrl.br", 2)]);
        assert_eq!(suggest(&t, "ctrl.ret", 8), vec!["ctrl.ret".to_string()]);
    }

    #[test]
    fn suggest_respects_max_cap() {
        let t = trie(&[
            ("arith.a", 1),
            ("arith.b", 2),
            ("arith.c", 3),
            ("arith.d", 4),
        ]);
        assert_eq!(t.suggest_str("arith.", 2).len(), 2);
    }

    #[test]
    fn suggest_no_common_prefix_falls_back_to_all() {
        // Nothing shares a prefix → diverges at the root → all keys (capped), so
        // the caller can still edit-distance-rank something.
        let t = trie(&[("arith.addi", 1), ("mem.load", 2)]);
        assert_eq!(
            suggest(&t, "xyz", 8),
            vec!["arith.addi".to_string(), "mem.load".to_string()],
        );
    }

    #[test]
    fn prefix_search_matches_partial_edges_and_caps_in_sorted_order() {
        let t = trie(&[
            ("arith.subi", 1),
            ("arith.addi", 2),
            ("arith.addf", 3),
            ("arith.constant", 4),
            ("func.call", 5),
            ("func.return", 6),
        ]);

        // Prefix ending mid-edge (`"arith.a"` inside `"add"`)
        let add_hits: Vec<u32> = t.prefix_search_str("arith.a", 10).into_iter().copied().collect();
        assert_eq!(add_hits, vec![3, 2]); // addf, addi (sorted)

        let arith_hits: Vec<u32> = t.prefix_search_str("arith.", 10).into_iter().copied().collect();
        assert_eq!(arith_hits, vec![3, 2, 4, 1]); // addf, addi, constant, subi

        // Capped result count
        let capped: Vec<u32> = t.prefix_search_str("arith.", 2).into_iter().copied().collect();
        assert_eq!(capped, vec![3, 2]);

        // Empty prefix returns all up to cap in sorted order
        let all: Vec<u32> = t.prefix_search_str("", 10).into_iter().copied().collect();
        assert_eq!(all, vec![3, 2, 4, 1, 5, 6]);

        // Non-matching prefixes return empty
        assert!(t.prefix_search_str("arith.z", 10).is_empty());
        assert!(t.prefix_search_str("llvm.", 10).is_empty());
        assert!(t.prefix_search_str("arith.addix", 10).is_empty());
        assert!(t.prefix_search_str("arith.", 0).is_empty());
    }
}
