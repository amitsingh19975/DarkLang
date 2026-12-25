//! The language guide and the tutorial that ship with every generated HTML site.
//!
//! The chapters are Markdown files in `book/`, built into the toolchain and rendered with the layout,
//! highlighter and stylesheet of the API reference. They are written flat (`book-*.html`,
//! `tutorial-*.html`) so the shared asset paths work from a `file://` URL.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::LazyLock;

use super::render::{html_escape, inline_md_to_html, markdown_to_html, render_layout};

struct Book {
    /// The page listing the chapters.
    home: &'static str,
    title: &'static str,
    summary: &'static str,
    /// The books of one family share a sidebar: the language's, or the IR's.
    ir: bool,
    /// `(page, Markdown)` in reading order. A chapter starts with its `# Title`.
    chapters: Vec<(Cow<'static, str>, Cow<'static, str>)>,
}

macro_rules! chapters {
    ($($page:literal),* $(,)?) => {
        vec![$((Cow::Borrowed($page), Cow::Borrowed(include_str!(concat!("book/", $page, ".md"))))),*]
    };
}

static BOOKS: LazyLock<Vec<Book>> = LazyLock::new(|| vec![
    Book {
        ir: false,
        home: "book",
        title: "The Dark Guide",
        summary: "The language, one topic at a time: from the first program to ownership, generics and concurrency.",
        chapters: chapters![
            "book-getting-started",
            "book-lexical",
            "book-variables",
            "book-types",
            "book-integers",
            "book-text",
            "book-functions",
            "book-operators",
            "book-control-flow",
            "book-loops",
            "book-patterns",
            "book-structs",
            "book-enums",
            "book-arrays",
            "book-collections",
            "book-iterators",
            "book-errors",
            "book-ownership",
            "book-generics",
            "book-traits",
            "book-closures",
            "book-context",
            "book-contracts",
            "book-attributes",
            "book-concurrency",
            "book-async",
            "book-parallel",
            "book-simd",
            "book-gpu",
            "book-modules",
            "book-testing",
            "book-ui-inspector",
            "book-docs",
            "book-ffi",
            "book-unsafe",
        ],
    },
    Book {
        ir: false,
        home: "comptime",
        title: "Compile time",
        summary: "Run code while compiling, inspect types, and build code: #run, #if, #for, #code and #insert.",
        chapters: chapters![
            "comptime-run",
            "comptime-if",
            "comptime-reflection",
            "comptime-extend",
            "comptime-rewrite",
            "comptime-code",
            "comptime-tokens",
        ],
    },
    Book {
        ir: false,
        home: "project",
        title: "Projects and packages",
        summary: "Configure a build with build.dk and share code with pkg.dk.",
        chapters: chapters![
            "project-build",
            "project-interceptors",
            "project-packages",
        ],
    },
    Book {
        ir: false,
        home: "tutorial",
        title: "Tutorial",
        summary: "Build a small to-do list step by step.",
        chapters: chapters![
            "tutorial-1-setup",
            "tutorial-2-model",
            "tutorial-3-list",
            "tutorial-4-change",
            "tutorial-5-errors",
            "tutorial-6-tests",
        ],
    },
    Book {
        ir: false,
        home: "reference",
        title: "Reference",
        summary: "A cheat sheet, the commands, and where to find things in the standard library.",
        chapters: chapters![
            "ref-cheatsheet",
            "ref-commands",
            "std-overview",
        ],
    },
    Book {
        ir: true,
        home: "ir",
        title: "The IR guide",
        summary: "DIL, the compiler's intermediate representation: write it, check it and run it.",
        chapters: chapters![
            "ir-getting-started",
            "ir-syntax",
            "ir-values-and-types",
            "ir-control-flow",
            "ir-memory",
            "ir-attributes",
            "ir-passes",
        ],
    },
    Book {
        ir: true,
        home: "irref",
        title: "IR reference",
        summary: "The syntax, the verifier, the passes, the VM and the JIT, and how to write a dialect.",
        chapters: super::ir::reference_chapters(),
    },
    Book {
        ir: true,
        home: "ops",
        title: "IR operations",
        summary: "Every operation of every dialect, taken from the dialects themselves.",
        chapters: super::ir::dialect_chapters(),
    },
]);

/// The `# Title` of a chapter and the Markdown after it.
fn split_title(md: &str) -> (&str, &str) {
    let (first, rest) = md.split_once('\n').unwrap_or((md, ""));
    (first.trim_start_matches('#').trim(), rest)
}

/// The Markdown before the first `## ` heading, then each heading with its text. A `## ` inside a
/// fenced block is code.
fn sections(md: &str) -> (String, Vec<(&str, String)>) {
    let mut lead = String::new();
    let mut sections: Vec<(&str, String)> = Vec::new();
    let mut fenced = false;
    for line in md.lines() {
        if line.starts_with("```") {
            fenced = !fenced;
        }
        match line.strip_prefix("## ") {
            Some(heading) if !fenced => sections.push((heading.trim(), String::new())),
            _ => {
                let body = sections.last_mut().map_or(&mut lead, |(_, body)| body);
                body.push_str(line);
                body.push('\n');
            }
        }
    }
    (lead, sections)
}

fn anchor(heading: &str) -> String {
    heading
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("-")
}

fn to_html(md: &str) -> String {
    markdown_to_html(md, &[], &Default::default())
}

fn sidebar(active: &str, ir: bool) -> String {
    let mut out = String::new();
    let (other, title) = if ir { ("book", "The language") } else { ("ir", "The IR (DIL)") };
    for book in BOOKS.iter().filter(|b| b.ir == ir) {
        let _ = writeln!(
            out,
            "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><a href=\"{}.html\">{}</a></div>\n  <ul class=\"nav-list\">",
            book.home,
            html_escape(book.title)
        );
        for (page, md) in &book.chapters {
            let class = if page == active { " is-active" } else { "" };
            let _ = writeln!(
                out,
                "    <li><a class=\"nav-link{class}\" href=\"{page}.html\"><span class=\"nav-link-name\">{}</span></a></li>",
                inline_md_to_html(split_title(md).0, &[])
            );
        }
        out.push_str("  </ul>\n</div>\n");
    }
    let _ = writeln!(out, "<div class=\"nav-group\">\n  <div class=\"nav-group-title\"><a href=\"{other}.html\">{title} →</a></div>\n</div>");
    out
}

fn pager(prev: Option<(&str, &str)>, next: Option<(&str, &str)>) -> String {
    let mut out = String::from("<nav class=\"prev-next\" aria-label=\"Chapter pagination\">\n");
    for (link, class, direction) in [(prev, "", "← Previous"), (next, " is-next", "Next →")] {
        if let Some((page, md)) = link {
            let _ = writeln!(
                out,
                "  <a class=\"pager-card{class}\" href=\"{page}.html\"><span class=\"pager-dir\">{direction}</span><span class=\"pager-label\">{}</span></a>",
                html_escape(split_title(md).0)
            );
        }
    }
    out.push_str("</nav>\n");
    out
}

fn card(out: &mut String, page: &str, title: &str, summary: &str) {
    let _ = writeln!(
        out,
        "    <div class=\"module-card\">\n      <div class=\"module-card-head\"><a class=\"module-card-title\" href=\"{page}.html\">{}</a></div>\n      <p class=\"module-card-summary\">{}</p>\n    </div>",
        html_escape(title),
        inline_md_to_html(summary, &[])
    );
}

/// The cards on the site's front page that lead to the guide and the tutorial.
pub(super) fn index_cards() -> String {
    let mut out = String::from(
        "<section class=\"pkg-section\">\n  <div class=\"pkg-section-head\"><h2>Learn Dark</h2></div>\n  <div class=\"module-grid\">\n",
    );
    for book in BOOKS.iter() {
        card(&mut out, book.home, book.title, book.summary);
    }
    out.push_str("  </div>\n</section>\n");
    out
}

/// `(name, href)` of every chapter and section, for the search box.
pub(super) fn search_entries() -> Vec<(String, String)> {
    let mut entries = Vec::new();
    for book in BOOKS.iter() {
        for (page, md) in &book.chapters {
            let (title, body) = split_title(md);
            let title = title.to_owned();
            for (heading, _) in sections(body).1 {
                entries.push((format!("{title}: {heading}"), format!("{page}.html#{}", anchor(heading))));
            }
            entries.push((title, format!("{page}.html")));
        }
    }
    entries
}

/// The home page of each book and a page for each chapter.
pub(super) fn pages(site_name: &str) -> Vec<(String, String)> {
    let mut files = Vec::new();
    for book in BOOKS.iter() {
        let mut body = format!(
            "<div class=\"page-eyebrow\">Learn Dark</div>\n<h1>{}</h1>\n<div class=\"lead\"><p>{}</p></div>\n<div class=\"module-grid\">\n",
            html_escape(book.title),
            html_escape(book.summary)
        );
        for (page, md) in &book.chapters {
            let (title, rest) = split_title(md);
            let first = sections(rest).0;
            let summary = first.trim().split("\n\n").next().unwrap_or("");
            let summary = if summary.starts_with("```") { "" } else { summary };
            card(&mut body, page, title, &summary.replace('\n', " "));
        }
        body.push_str("</div>\n");
        let layout = |page: &str, title: &str, class: &str, body: &str, toc: &str, pager: &str| {
            let crumb = if page == book.home {
                format!("<span class=\"crumb-current\">{}</span>", html_escape(book.title))
            } else {
                format!(
                    "<a href=\"{}.html\">{}</a><span class=\"crumb-sep\">/</span><span class=\"crumb-current\">{}</span>",
                    book.home,
                    html_escape(book.title),
                    html_escape(title)
                )
            };
            (
                format!("{page}.html"),
                render_layout(&format!("{title} — {}", book.title), site_name, class, &crumb, &sidebar(page, book.ir), body, toc, pager),
            )
        };
        let first = book.chapters.first().map(|(p, m)| (p.as_ref(), m.as_ref()));
        files.push(layout(book.home, book.title, "is-index", &body, "", &pager(None, first)));

        for (i, (page, md)) in book.chapters.iter().enumerate() {
            let at = |j: usize| book.chapters.get(j).map(|(p, m)| (p.as_ref(), m.as_ref()));
            let (title, rest) = split_title(md);
            let (lead, parts) = sections(rest);
            let mut body = format!(
                "<div class=\"page-eyebrow\">{}</div>\n<h1>{}</h1>\n{}",
                html_escape(book.title),
                inline_md_to_html(title, &[]),
                to_html(&lead)
            );
            let mut toc = String::new();
            for (heading, text) in &parts {
                let id = anchor(heading);
                let _ = write!(
                    body,
                    "<h2 class=\"book-heading\" id=\"{id}\">{}</h2>\n{}",
                    inline_md_to_html(heading, &[]),
                    to_html(text)
                );
                let _ = writeln!(toc, "    <li><a class=\"toc-link\" href=\"#{id}\">{}</a></li>", html_escape(heading));
            }
            if !toc.is_empty() {
                toc = format!(
                    "<aside class=\"toc\" aria-label=\"On this page\">\n  <div class=\"toc-title\">On this page</div>\n  <ul class=\"toc-list\">\n{toc}  </ul>\n</aside>\n"
                );
            }
            let prev = i.checked_sub(1).and_then(at);
            let next = at(i + 1);
            files.push(layout(page, title, "is-book", &body, &toc, &pager(prev, next)));
        }
    }
    files
}
