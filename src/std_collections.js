window.DARK_SRC_FILE = {
  "module": "std.collections",
  "file": "std/collections.dk",
  "docHref": "std_collections.html",
  "lines": [
    "<span class=\"tok-cmt\">//! Heap-allocated standard collection types ([`Vec`], [`Dict`], [`Set`], [`Deque`], [`BinaryHeap`]).</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! All collections allocate through the ambient `context.allocator` active when they are constructed:</span>",
    "<span class=\"tok-cmt\">//! - [`Vec`] (`std.collections.vec`): growable contiguous array (`[..]T`).</span>",
    "<span class=\"tok-cmt\">//! - [`Dict`] (`std.collections.dict`): SwissTable hash map (`[K: V]`).</span>",
    "<span class=\"tok-cmt\">//! - [`Set`] (`std.collections.set`): SwissTable hash set backed by `Dict(T, ())`.</span>",
    "<span class=\"tok-cmt\">//! - [`Deque`] (`std.collections.deque`): power-of-2 ring-buffer double-ended queue.</span>",
    "<span class=\"tok-cmt\">//! - [`BinaryHeap`] (`std.collections.binary_heap`): priority queue backed by a binary max-heap.</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! [`Vec`] and [`Dict`] are re-exported in `std.prelude`.</span>",
    "",
    "<span class=\"tok-kw\">use</span>.export std.collections.vec.{ <span class=\"tok-type\">Vec</span> }",
    "<span class=\"tok-kw\">use</span>.export std.collections.dict.{ <span class=\"tok-type\">Dict</span>, <span class=\"tok-type\">DictIter</span>, <span class=\"tok-type\">DictKeys</span>, <span class=\"tok-type\">DictValues</span> }",
    "<span class=\"tok-kw\">use</span>.export std.collections.set.{ <span class=\"tok-type\">Set</span> }",
    "<span class=\"tok-kw\">use</span>.export std.collections.deque.{ <span class=\"tok-type\">Deque</span> }",
    "<span class=\"tok-kw\">use</span>.export std.collections.binary_heap.{ <span class=\"tok-type\">BinaryHeap</span> }"
  ]
};
