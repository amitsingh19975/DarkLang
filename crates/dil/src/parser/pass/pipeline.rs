//! An ordered list of passes over the ops that match a target, and its text form.
//!
//! ```text
//! verify, func(cse, dce), scf.for(licm), verify
//! ```
//!
//! A bare name is a pass. `target(…)` is a nested pipeline over the matching ops inside each target
//! of the one around it. Targets are `module`, `func` (or `function`), `any`, an op name
//! (`scf.for`, anything with a dot) or `flags=<bits>`. The top level runs over the module; writing
//! `module(…)` around it is allowed and means the same.

use std::{collections::BTreeMap, fmt};

use crate::parser::{
    ir::flags::OpFlags,
    pass::{Pass, PassTarget},
    utils::closest_match,
};

pub enum Step {
    Pass(Box<dyn Pass>),
    /// Runs on the matching ops *inside* each target of the parent.
    Nested(Pipeline),
}

pub struct Pipeline {
    pub(crate) target: PassTarget,
    pub(crate) steps: Vec<Step>,
}

impl Pipeline {
    pub fn new(target: PassTarget) -> Self {
        Pipeline {
            target,
            steps: Vec::new(),
        }
    }

    pub fn add(&mut self, pass: impl Pass) -> &mut Self {
        self.steps.push(Step::Pass(Box::new(pass)));
        self
    }

    /// Adds the steps of `other` after this pipeline's own: two pipelines run one after the other.
    pub fn append(&mut self, other: Pipeline) -> &mut Self {
        self.steps.extend(other.steps);
        self
    }

    pub fn nest(&mut self, target: PassTarget) -> &mut Pipeline {
        self.steps.push(Step::Nested(Pipeline::new(target)));
        match self.steps.last_mut() {
            Some(Step::Nested(p)) => p,
            _ => unreachable!("a step was just added"),
        }
    }

    /// Runs `check` after every pass that is not itself a `verify-*`, nested pipelines included:
    /// a pass that breaks the IR is then the one named in the report.
    pub fn verify_each(&mut self, check: &dyn Fn() -> Box<dyn Pass>) {
        let steps = std::mem::take(&mut self.steps);
        for step in steps {
            match step {
                Step::Pass(pass) => {
                    let verifier = pass.name().starts_with("verify");
                    self.steps.push(Step::Pass(pass));
                    if !verifier {
                        self.steps.push(Step::Pass(check()));
                    }
                }
                Step::Nested(mut inner) => {
                    inner.verify_each(check);
                    self.steps.push(Step::Nested(inner));
                }
            }
        }
    }

    pub fn target(&self) -> &PassTarget {
        &self.target
    }

    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The pipeline as text, `target(step, step, …)`, which [`parse`](Self::parse) reads back to
    /// the same pipeline. Used by `--print-pipeline` and for the description instrumentation shows.
    pub fn describe(&self) -> String {
        let steps: Vec<String> = self
            .steps
            .iter()
            .map(|step| match step {
                Step::Pass(pass) => pass.name().to_owned(),
                Step::Nested(inner) => inner.describe(),
            })
            .collect();
        format!("{}({})", describe_target(&self.target), steps.join(", "))
    }

    /// Builds a pipeline from its text form, naming passes through `registry`.
    ///
    /// The result is a pipeline over the module. An error says where in `text` the problem is,
    /// and for an unknown pass or target suggests the nearest name.
    pub fn parse(text: &str, registry: &PassRegistry) -> Result<Pipeline, PipelineParseError> {
        let mut parser = Parser {
            text,
            at: 0,
            registry,
        };
        parser.skip_space();
        // `module(…)` around everything is the same as nothing around it
        let root = if parser.peek_module_wrapper() {
            let (target, steps) = parser.item_with_target()?;
            parser.skip_space();
            if !parser.done() {
                return Err(parser.error("expected the end of the pipeline"));
            }
            Pipeline { target, steps }
        } else {
            let steps = parser.steps(None)?;
            Pipeline {
                target: PassTarget::Module,
                steps,
            }
        };
        Ok(root)
    }
}

impl fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

// MARK: Targets as text

fn describe_target(target: &PassTarget) -> String {
    match target {
        PassTarget::Module => "module".to_owned(),
        PassTarget::Function => "func".to_owned(),
        PassTarget::Named(name) => (*name).to_owned(),
        PassTarget::Flagged(flags) => format!("flags={}", flags.bits()),
        PassTarget::Any => "any".to_owned(),
    }
}

/// `module`, `func`, `any`, `flags=N` or an op name (it has a dot).
fn parse_target(word: &str) -> Option<PassTarget> {
    Some(match word {
        "module" => PassTarget::Module,
        "func" | "function" => PassTarget::Function,
        "any" => PassTarget::Any,
        _ => {
            if let Some(bits) = word.strip_prefix("flags=") {
                return bits
                    .parse::<u32>()
                    .ok()
                    .map(|b| PassTarget::Flagged(OpFlags::from_bits_retain(b)));
            }
            if word.contains('.') {
                // an op name lives as long as the program: a handful of them per run
                PassTarget::Named(Box::leak(word.to_owned().into_boxed_str()))
            } else {
                return None;
            }
        }
    })
}

// MARK: Registry

type Make = Box<dyn Fn() -> Box<dyn Pass> + Send + Sync>;

/// Pass names to constructors, so a pipeline can be written as text (`--pass-pipeline`).
///
/// ```ignore
/// let mut registry = PassRegistry::new();
/// registry.register("dce", || DcePass::default());
/// let pipeline = Pipeline::parse("func(dce), verify", &registry)?;
/// ```
#[derive(Default)]
pub struct PassRegistry {
    passes: BTreeMap<&'static str, Make>,
}

impl PassRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes `name` available. A later registration of the same name replaces the earlier one.
    pub fn register<P: Pass>(
        &mut self,
        name: &'static str,
        make: impl Fn() -> P + Send + Sync + 'static,
    ) -> &mut Self {
        self.passes.insert(name, Box::new(move || Box::new(make())));
        self
    }

    pub fn contains(&self, name: &str) -> bool {
        self.passes.contains_key(name)
    }

    /// The registered names, sorted.
    pub fn names(&self) -> Vec<&'static str> {
        self.passes.keys().copied().collect()
    }

    /// A new instance of the pass `name`.
    pub fn make(&self, name: &str) -> Option<Box<dyn Pass>> {
        self.passes.get(name).map(|make| make())
    }
}

// MARK: Errors

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineParseError {
    /// Byte offset in the text.
    pub at: usize,
    pub message: String,
}

impl fmt::Display for PipelineParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pipeline, at byte {}: {}", self.at, self.message)
    }
}

impl std::error::Error for PipelineParseError {}

// MARK: Parsing

struct Parser<'a> {
    text: &'a str,
    at: usize,
    registry: &'a PassRegistry,
}

impl Parser<'_> {
    fn done(&self) -> bool {
        self.at >= self.text.len()
    }

    fn peek(&self) -> Option<char> {
        self.text[self.at..].chars().next()
    }

    fn skip_space(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.at += 1;
        }
    }

    fn error(&self, message: impl Into<String>) -> PipelineParseError {
        PipelineParseError {
            at: self.at,
            message: message.into(),
        }
    }

    fn word(&mut self) -> &str {
        let start = self.at;
        while self
            .peek()
            .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '='))
        {
            self.at += self.peek().map_or(0, char::len_utf8);
        }
        &self.text[start..self.at]
    }

    /// Whether the text starts with `module(`.
    fn peek_module_wrapper(&self) -> bool {
        self.text[self.at..].starts_with("module(") || self.text[self.at..].starts_with("module (")
    }

    /// `target(step, …)` at the current position, as the target and its steps.
    fn item_with_target(&mut self) -> Result<(PassTarget, Vec<Step>), PipelineParseError> {
        let start = self.at;
        let word = self.word().to_owned();
        let target = parse_target(&word).ok_or_else(|| {
            self.at = start;
            self.unknown("target", &word, &["module", "func", "any"])
        })?;
        self.skip_space();
        if self.peek() != Some('(') {
            return Err(self.error(format!(
                "`{word}` is a target: it needs its passes in parentheses"
            )));
        }
        self.at += 1;
        let steps = self.steps(Some(')'))?;
        Ok((target, steps))
    }

    /// Steps separated by commas, up to `close` (consumed) or the end of the text.
    fn steps(&mut self, close: Option<char>) -> Result<Vec<Step>, PipelineParseError> {
        let mut steps = Vec::new();
        loop {
            self.skip_space();
            match (self.peek(), close) {
                (Some(c), Some(want)) if c == want => {
                    self.at += 1;
                    return Ok(steps);
                }
                (None, Some(want)) => return Err(self.error(format!("missing `{want}`"))),
                (None, None) => return Ok(steps),
                (Some(')'), None) => return Err(self.error("unmatched `)`")),
                _ => {}
            }

            let start = self.at;
            let word = self.word().to_owned();
            if word.is_empty() {
                return Err(self.error(format!(
                    "expected a pass or a target, found `{}`",
                    self.peek().unwrap_or(' ')
                )));
            }
            self.skip_space();
            if self.peek() == Some('(') {
                self.at = start;
                let (target, inner) = self.item_with_target()?;
                steps.push(Step::Nested(Pipeline {
                    target,
                    steps: inner,
                }));
            } else {
                match self.registry.make(&word) {
                    Some(pass) => steps.push(Step::Pass(pass)),
                    None => {
                        self.at = start;
                        let names = self.registry.names();
                        return Err(self.unknown("pass", &word, &names));
                    }
                }
            }

            self.skip_space();
            match self.peek() {
                Some(',') => self.at += 1,
                Some(c) if Some(c) == close => {}
                None if close.is_none() => {}
                None => return Err(self.error(format!("missing `{}`", close.unwrap_or(')')))),
                Some(')') if close.is_none() => return Err(self.error("unmatched `)`")),
                Some(c) => return Err(self.error(format!("expected `,` or the end, found `{c}`"))),
            }
        }
    }

    fn unknown(&self, what: &str, word: &str, known: &[&str]) -> PipelineParseError {
        let mut message = format!("unknown {what} `{word}`");
        if let Some((nearest, _)) = closest_match(word, known, 3) {
            message.push_str(&format!(", did you mean `{nearest}`?"));
        }
        self.error(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ir::ids::OpId;
    use crate::parser::pass::{PassCx, PassResult};

    macro_rules! test_pass {
        ($ty:ident, $name:literal) => {
            struct $ty;
            impl Pass for $ty {
                fn name(&self) -> &'static str {
                    $name
                }
                fn run(&mut self, _: &mut PassCx<'_>, _: OpId) -> PassResult {
                    Ok(())
                }
            }
        };
    }
    test_pass!(Cse, "cse");
    test_pass!(Dce, "dce");
    test_pass!(Licm, "licm");
    test_pass!(Verify, "verify");

    fn registry() -> PassRegistry {
        let mut r = PassRegistry::new();
        r.register("cse", || Cse)
            .register("dce", || Dce)
            .register("licm", || Licm)
            .register("verify", || Verify);
        r
    }

    #[test]
    fn a_flat_list_is_a_pipeline_over_the_module() {
        let p = Pipeline::parse("verify, dce", &registry()).unwrap();
        assert_eq!(*p.target(), PassTarget::Module);
        assert_eq!(p.describe(), "module(verify, dce)");
        assert_eq!(p.steps().len(), 2);
    }

    #[test]
    fn nested_targets_and_every_kind_of_target() {
        let p = Pipeline::parse(
            "verify, func(cse, dce), scf.for(licm), any(dce), flags=32768(verify)",
            &registry(),
        )
        .unwrap();
        assert_eq!(
            p.describe(),
            "module(verify, func(cse, dce), scf.for(licm), any(dce), flags=32768(verify))"
        );
        let Step::Nested(func) = &p.steps()[1] else {
            panic!("a nested pipeline")
        };
        assert_eq!(*func.target(), PassTarget::Function);
        let Step::Nested(flagged) = &p.steps()[4] else {
            panic!("a nested pipeline")
        };
        assert_eq!(
            *flagged.target(),
            PassTarget::Flagged(OpFlags::ISOLATED_FROM_ABOVE)
        );
    }

    #[test]
    fn describe_is_read_back_to_the_same_pipeline() {
        let first = Pipeline::parse("dce, function(cse, func(dce)), verify", &registry()).unwrap();
        let again = Pipeline::parse(&first.describe(), &registry()).unwrap();
        assert_eq!(first.describe(), again.describe());
        // a pipeline built in code prints the same way
        let mut built = Pipeline::new(PassTarget::Module);
        built.add(Dce);
        built.nest(PassTarget::Function).add(Cse);
        assert_eq!(built.describe(), "module(dce, func(cse))");
    }

    #[test]
    fn whitespace_and_an_explicit_module_wrapper_do_not_matter() {
        let a = Pipeline::parse("  func ( cse ,dce )  ", &registry()).unwrap();
        let b = Pipeline::parse("module(func(cse, dce))", &registry()).unwrap();
        assert_eq!(a.describe(), b.describe());
        assert!(Pipeline::parse("", &registry()).unwrap().is_empty());
    }

    #[test]
    fn mistakes_say_where_and_suggest() {
        let e = Pipeline::parse("verify, dcee", &registry()).unwrap_err();
        assert_eq!(e.at, 8);
        assert!(
            e.message.contains("unknown pass `dcee`") && e.message.contains("did you mean `dce`"),
            "{e}"
        );

        let e = Pipeline::parse("fun(cse)", &registry()).unwrap_err();
        assert!(
            e.message.contains("unknown target `fun`") && e.message.contains("`func`"),
            "{e}"
        );

        let e = Pipeline::parse("func(cse", &registry()).unwrap_err();
        assert!(e.message.contains("missing `)`"), "{e}");

        let e = Pipeline::parse("cse)", &registry()).unwrap_err();
        assert!(e.message.contains("unmatched"), "{e}");

        let e = Pipeline::parse("cse dce", &registry()).unwrap_err();
        assert!(e.message.contains("expected `,`"), "{e}");

        let e = Pipeline::parse("func", &registry()).unwrap_err();
        assert!(
            e.message.contains("unknown pass `func`") || e.message.contains("needs its passes"),
            "{e}"
        );
    }

    #[test]
    fn the_registry_lists_and_makes() {
        let r = registry();
        assert_eq!(r.names(), ["cse", "dce", "licm", "verify"]);
        assert!(r.contains("cse") && !r.contains("nope"));
        assert_eq!(r.make("licm").unwrap().name(), "licm");
        assert!(r.make("nope").is_none());
    }
}
