window.DARK_SRC_FILE = {
  "module": "std.prelude",
  "file": "std/prelude.dk",
  "docHref": "std_prelude.html",
  "lines": [
    "<span class=\"tok-cmt\">//! Standard library prelude automatically imported into every Dark file outside `core` and `std`</span>",
    "<span class=\"tok-cmt\">//! when the `std` library is loaded.</span>",
    "<span class=\"tok-cmt\">//!</span>",
    "<span class=\"tok-cmt\">//! Local declarations and explicit `use` imports in a file always shadow prelude names.</span>",
    "",
    "<span class=\"tok-kw\">use</span> .string.{ <span class=\"tok-type\">String</span> }",
    "<span class=\"tok-kw\">use</span> .collections.vec.{ <span class=\"tok-type\">Vec</span> }",
    "<span class=\"tok-kw\">use</span> .collections.dict.{ <span class=\"tok-type\">Dict</span> }",
    "<span class=\"tok-kw\">use</span> .box.{ <span class=\"tok-type\">Box</span> }",
    "<span class=\"tok-kw\">use</span> .any.{ <span class=\"tok-type\">Any</span>, <span class=\"tok-type\">AnyView</span> }",
    "<span class=\"tok-kw\">use</span> .allocator.{ <span class=\"tok-type\">Allocator</span>, <span class=\"tok-type\">Align</span>, <span class=\"tok-type\">HeapAllocator</span> }",
    "<span class=\"tok-kw\">use</span> .context.{ <span class=\"tok-type\">Context</span>, context }",
    "<span class=\"tok-kw\">use</span> .io.{ <span class=\"tok-type\">Stdout</span> }",
    "<span class=\"tok-kw\">use</span> .tensor.{ <span class=\"tok-type\">Tensor</span> }"
  ]
};
