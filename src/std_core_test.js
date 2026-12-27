window.DARK_SRC_FILE = {
  "module": "std.core.test",
  "file": "std/core/test.dk",
  "docHref": "std_core_test.html",
  "lines": [
    "<span class=\"tok-cmt\">//! Core `#[test]` tag declaration shared by `std.core` and `std.testing`.</span>",
    "",
    "<span class=\"tok-kw\">use</span> .base.{ <span class=\"tok-type\">bool</span> }",
    "<span class=\"tok-kw\">use</span> .meta.{ tag }",
    "<span class=\"tok-kw\">use</span> .option.{ <span class=\"tok-type\">Option</span> }",
    "<span class=\"tok-kw\">use</span> .<span class=\"tok-type\">str</span>.{ <span class=\"tok-type\">str</span> }",
    "",
    "<span class=\"tok-cmt\">/// Configuration payload for the `#[test]` tag.</span>",
    "<span class=\"tok-type\">TestConfig</span> :: <span class=\"tok-kw\">struct</span> {",
    "    <span class=\"tok-cmt\">/// Expect the test to panic with a message containing this substring.</span>",
    "    panics: <span class=\"tok-type\">Option</span>(<span class=\"tok-type\">str</span>) = .none,",
    "    <span class=\"tok-cmt\">/// Mark this test as slow (skipped by `dark test --skip-slow`).</span>",
    "    slow: <span class=\"tok-type\">bool</span> = <span class=\"tok-kw\">false</span>,",
    "    <span class=\"tok-cmt\">/// Skip this test with an explanation.</span>",
    "    ignore: <span class=\"tok-type\">Option</span>(<span class=\"tok-type\">str</span>) = .none,",
    "}",
    "",
    "<span class=\"tok-cmt\">/// Marks a function as a test discovered and executed by `dark test`.</span>",
    "<span class=\"tok-fn\">test</span> :: tag(<span class=\"tok-type\">TestConfig</span>)"
  ]
};
