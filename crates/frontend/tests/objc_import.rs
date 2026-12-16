//! End-to-end integration tests for Phase 3 Objective-C interop (`use @objc(...)`):
//! - Real Apple `Foundation.framework` (`NSString`, `NSMutableArray`, `NSNumber`, `View(str)`, ARC `@drop`)
//! - Custom `.m`/`.h` `.dylib` with `@interface`, `@property`, `@protocol`, `NS_ENUM`, C structs,
//!   `.retain()` reference counting, and automatic `-dealloc` verification via `@drop`
//! - `exceptions = true` catching `NSException` (`NSRangeException`) as Dark `Result(T, str)`
//! - Real Apple `Metal.framework` (`MTLCreateSystemDefaultDevice()`, `id<MTLDevice>`, `id<MTLBuffer>`)
//! - `@unsafe` by default enforcement.

#![cfg(target_os = "macos")]

use std::path::Path;
use std::process::Command;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, Workspace};

const CORE_FILES: &[&str] = &[
    "syntax.dk", "base.dk", "int.dk", "float.dk", "softfloat.dk", "math.dk", "simd.dk", "ops.dk", "index.dk", "deref.dk",
    "ptr.dk", "mem.dk", "array.dk", "slice.dk", "view.dk", "char.dk", "str.dk", "cmp.dk",
    "convert.dk", "error.dk", "option.dk", "result.dk", "range.dk", "iter.dk", "trait.dk",
    "literal.dk", "loc.dk", "diag.dk", "assert.dk", "compiler.dk", "reflection.dk", "dyn.dk",
    "keypath.dk", "enum.dk", "fmt.dk", "loop.dk", "meta.dk", "time.dk",
];

fn run_dark(src: &str, args: &[Value]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut cfg = BuildConfig::default();
    cfg.mode = BuildMode::Debug;
    fe.set_build_config(cfg);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core"));
    for name in CORE_FILES {
        let path = core_dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap();
        fe.add_file(core, &format!("core/{name}"), text);
    }
    let app = fe.add_package("app");
    let source = format!(
        "use std.core.base\nuse.syntax std.core.syntax\nuse std.core.ptr.{{ Ptr }}\n{src}"
    );
    let file: FileId = fe.add_file(app, "main.dk", source);
    let out = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    if !matches!(out, Outcome::Done) {
        return Err(format!("import failed:\n{}", consumer.take()));
    }
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");

    let prog = lower(&mut fe, &[main_entity]);
    let report = consumer.take();
    let prog = match prog {
        Ok(p) => p,
        Err(e) => return Err(format!("lower failed: {e}\n{report}")),
    };
    if !report.is_empty() {
        return Err(format!("unexpected diagnostics:\n{report}"));
    }
    let main_sym = prog.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).map_err(|e| format!("vm load failed: {e}"))?;
    vm.call(&main_sym, args)
}

#[test]
fn objc_import_foundation_nsstring_nsmutablearray_and_arc_drop_end_to_end() {
    let src = r#"
use std.core.str.{ str }

fnd :: use @objc(
    "<Foundation/Foundation.h>",
    framework = "Foundation",
    classes = ["NSString", "NSMutableArray", "NSNumber"],
)

darkStrLen :: fn(s: str) -> i64 = s.len().to(i64)

main :: fn() -> i64 {
    // 1. `NSString.fromStr` + `asStr` + implicit `View(str)` + category method `stringByAppendingString:`
    s1 := unsafe { fnd.NSString.fromStr("Hello ") }
    s2 := unsafe { fnd.NSString.fromStr("ObjC!") }
    combined := unsafe { s1.stringByAppendingString(s2) }
    if combined.asStr() != "Hello ObjC!" { return -1 }
    // Implicit `View(str)` coercion directly into a pure Dark function!
    len_score := darkStrLen(combined) // 11

    // 2. `NSMutableArray` + `NSNumber` + ARC `@drop`
    arr := unsafe { fnd.NSMutableArray.array() }
    if !arr.isEmpty() || arr.len() != 0 { return -2 }

    num := unsafe { fnd.NSNumber.numberWithInt(42) }
    unsafe {
        arr.addObject(combined.asId())
        arr.addObject(num.asId())
    }
    if arr.len() != 2 || arr.isEmpty() { return -3 }

    // Fetch item 1 (`NSNumber`) and downcast via `fromId`
    item1 := unsafe { arr.objectAtIndex(1) }
    n42 := unsafe { fnd.NSNumber.fromId(item1) }
    val := unsafe { n42.intValue().to(i64) } // 42

    // Fetch item 0 (`NSString`) and read back its UTF-8 text
    item0 := unsafe { arr.objectAtIndex(0) }
    s_back := unsafe { fnd.NSString.fromId(item0) }
    if s_back.asStr() != "Hello ObjC!" { return -4 }

    // 11 + 42 + 2 = 55 (all ObjC handles automatically release via `@drop`!)
    return len_score + val + arr.len().to(i64)
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("Foundation NSString/NSMutableArray/NSNumber must run"),
        Value::Int(55)
    );
}

#[test]
fn objc_import_custom_dylib_class_properties_protocols_and_dealloc_arc_end_to_end() {
    let dir = std::env::temp_dir().join("dark_objc_import_demo_test");
    let _ = std::fs::create_dir_all(&dir);
    let h_path = dir.join("demo_objc.h");
    let m_path = dir.join("demo_objc.m");
    let lib_path = dir.join("libdemo_objc.dylib");

    std::fs::write(
        &h_path,
        r#"
#import <Foundation/Foundation.h>

typedef NS_ENUM(int32_t, ScaleMode) {
    ScaleModeNormal = 1,
    ScaleModeBoost = 10,
};

typedef struct ObjCPair {
    int32_t a;
    int32_t b;
} ObjCPair;

@protocol Scorable <NSObject>
- (int32_t)score;
@end

@interface ObjCCounter : NSObject <Scorable>
@property (nonatomic, assign) int32_t value;
- (nonnull instancetype)initWithStart:(int32_t)start deallocTarget:(int32_t * _Nullable)target;
- (void)addDelta:(int32_t)delta mode:(ScaleMode)mode;
- (ObjCPair)makePairWithOffset:(int32_t)off;
- (int32_t)sumPair:(ObjCPair)p;
+ (int32_t)bonus;
@end

id<Scorable> _Nonnull make_scorable(int32_t start);
"#,
    )
    .unwrap();

    std::fs::write(
        &m_path,
        r#"
#import "demo_objc.h"

@implementation ObjCCounter {
    int32_t *_deallocTarget;
}

- (nonnull instancetype)initWithStart:(int32_t)start deallocTarget:(int32_t * _Nullable)target {
    self = [super init];
    if (self) {
        _value = start;
        _deallocTarget = target;
    }
    return self;
}

- (void)dealloc {
    if (_deallocTarget) {
        *_deallocTarget += 100;
    }
}

- (void)addDelta:(int32_t)delta mode:(ScaleMode)mode {
    _value += delta * (int32_t)mode;
}

- (ObjCPair)makePairWithOffset:(int32_t)off {
    ObjCPair p = { _value, _value + off };
    return p;
}

- (int32_t)sumPair:(ObjCPair)p {
    return p.a + p.b;
}

- (int32_t)score {
    return _value * 2;
}

+ (int32_t)bonus {
    return 7;
}
@end

id<Scorable> _Nonnull make_scorable(int32_t start) {
    return [[ObjCCounter alloc] initWithStart:start deallocTarget:NULL];
}
"#,
    )
    .unwrap();

    let mut cmd = Command::new("clang");
    cmd.arg("-shared")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-fobjc-arc")
        .arg("-framework")
        .arg("Foundation");
    if let Some(sysroot) = dark_lang_clang_import::detect_sysroot() {
        cmd.arg("-isysroot").arg(sysroot);
    }
    let status = cmd
        .arg(&m_path)
        .arg("-o")
        .arg(&lib_path)
        .status()
        .expect("run clang to compile test ObjC library");
    assert!(status.success(), "clang failed to compile libdemo_objc.dylib");

    let inc_str = dir.to_string_lossy().replace('\\', "\\\\");
    let lib_str = lib_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
objc :: use @objc(
    "demo_objc.h",
    include = "{inc_str}",
    lib = "{lib_str}",
    framework = "Foundation",
)

main :: fn() -> i64 {{
    // 1. Custom ObjC class with `@property`, `NS_ENUM`, C structs, `.retain()`, and automatic `-dealloc`!
    dealloc_hits := 0i32
    counter_score := 0i64
    {{
        match unsafe {{ objc.ObjCCounter.alloc() }} {{
            .some(r) => {{
                c := unsafe {{ r.initWithStart_deallocTarget(10, Ptr.of(dealloc_hits)) }}
                // Hold an extra strong ARC reference via `.retain()`
                c2 := c.retain()
                unsafe {{
                    c.addDelta_mode(3, objc.ScaleModeBoost)  // 10 + 30 = 40
                    c.addDelta_mode(2, objc.ScaleModeNormal) // 40 + 2 = 42
                    c.setValue(c.value() + 1)                // 43
                }}
                // Struct return & struct argument across ObjC ABI
                p := unsafe {{ c.makePairWithOffset(5) }}    // (43, 48)
                psum := unsafe {{ c.sumPair(p) }}            // 91
                if p.a != 43 || p.b != 48 || psum != 91 {{ return -1 }}

                // Verify `c2` sees the same mutated object and `-dealloc` hasn't run yet!
                if dealloc_hits != 0 {{ return -2 }}
                if unsafe {{ c2.value() }} != 43 {{ return -3 }}
                counter_score = psum.to(i64) + unsafe {{ objc.ObjCCounter.bonus().to(i64) }} // 91 + 7 = 98
            }},
            .none => return -4,
        }}
    }}
    // Both `c` and `c2` have now been released via `@drop` -> `-dealloc` MUST have run exactly once!
    if dealloc_hits != 100 {{ return -5 }}

    // 2. Protocol dispatch (`id<Scorable>`) returned from C function `make_scorable`
    sc := unsafe {{ objc.make_scorable(15) }}
    sc_val := unsafe {{ sc.score().to(i64) }} // 30

    // 98 + 100 + 30 = 228
    return counter_score + dealloc_hits.to(i64) + sc_val
}}
"#
    );

    assert_eq!(
        run_dark(&src, &[]).expect("custom ObjC library + ARC dealloc + protocol must run"),
        Value::Int(228)
    );
}

#[test]
fn objc_import_nsexception_as_dark_result_end_to_end() {
    let src = r#"
fnd :: use @objc(
    "<Foundation/Foundation.h>",
    framework = "Foundation",
    classes = ["NSMutableArray", "NSNumber"],
    exceptions = true,
)

main :: fn() -> i64 {
    return unsafe {
        match fnd.NSMutableArray.array() {
            .ok(arr) => {
                // Out-of-bounds `objectAtIndex:999` raises `NSRangeException` -> caught as `.err(msg)`!
                oob := match arr.objectAtIndex(999) {
                    .ok(_) => -100i64,
                    .err(msg) => if msg.len() > 0 { 100i64 } else { -50i64 },
                }
                // Valid call returns `.ok(...)`
                num := match fnd.NSNumber.numberWithInt(23) {
                    .ok(n) => n,
                    .err(_) => return -200,
                }
                _ := arr.addObject(num.asId())
                hit := match arr.objectAtIndex(0) {
                    .ok(item) => {
                        n := fnd.NSNumber.fromId(item)
                        match n.intValue() {
                            .ok(v) => v.to(i64),
                            .err(_) => -300i64,
                        }
                    },
                    .err(_) => -400i64,
                }
                oob + hit // 100 + 23 = 123
            },
            .err(_) => -500i64,
        }
    }
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("ObjC NSException -> Result(T, str) must run"),
        Value::Int(123)
    );
}

#[test]
fn objc_import_metal_framework_gpu_device_and_buffer_end_to_end() {
    let src = r#"
mtl :: use @objc(
    "<Foundation/Foundation.h>",
    "<Metal/Metal.h>",
    framework = ["Metal", "Foundation"],
    classes = ["MTLDevice", "MTLBuffer", "NSString"],
)

main :: fn() -> i64 {
    dev_opt := unsafe { mtl.MTLCreateSystemDefaultDevice() }
    match dev_opt {
        .some(dev) => {
            // Query real Apple GPU device name via `id<MTLDevice>.name -> NSString`
            gpu_name := unsafe { dev.name() }
            if gpu_name.asStr().len() == 0 { return -1 }

            // Allocate a real 64-byte shared Metal GPU buffer (`MTLResourceStorageModeShared = 0`)
            buf_opt := unsafe { dev.newBufferWithLength_options(64u64, 0u64) }
            match buf_opt {
                .some(buf) => {
                    len := unsafe { buf.length().to(i64) } // 64
                    // Write and read back through GPU shared memory `contents()`
                    ptr := unsafe { buf.contents().cast(i32) }
                    unsafe {
                        ptr.write(17i32)
                        ptr.add(1).write(19i32)
                    }
                    sum := unsafe { (ptr.read() + ptr.add(1).read()).to(i64) } // 36
                    return len + sum // 64 + 36 = 100
                },
                .none => return -2,
            }
        },
        // In headless CI without a Metal GPU, still succeed cleanly if no GPU device exists.
        .none => return 100,
    }
}
"#;
    assert_eq!(
        run_dark(src, &[]).expect("Metal framework GPU device & buffer must run"),
        Value::Int(100)
    );
}

#[test]
fn objc_import_methods_are_unsafe_by_default() {
    let src = r#"
fnd :: use @objc(
    "<Foundation/Foundation.h>",
    framework = "Foundation",
    classes = ["NSString"],
)

main :: fn() -> i64 {
    s := fnd.NSString.fromStr("hi")
    return s.asStr().len().to(i64)
}
"#;
    let err = run_dark(src, &[]).expect_err("calling imported ObjC method without unsafe must fail");
    assert!(
        err.contains("unsafe"),
        "expected unsafe diagnostic when calling imported ObjC method in safe code, got:\n{err}"
    );
}

#[test]
fn objc_import_blocks_bridged_from_dark_functions_end_to_end() {
    let dir = std::env::temp_dir().join("dark_objc_block_demo_test");
    let _ = std::fs::create_dir_all(&dir);
    let h_path = dir.join("blk.h");
    let m_path = dir.join("blk.m");
    let lib_path = dir.join("libblk_objc.dylib");

    std::fs::write(
        &h_path,
        r#"
#import <Foundation/Foundation.h>

@interface BlockRunner : NSObject
+ (int32_t)applyTransform:(int32_t (^)(int32_t))fn toValue:(int32_t)x;
+ (int32_t)combine:(int32_t (^)(int32_t, int32_t))fn a:(int32_t)a b:(int32_t)b;
@end
"#,
    )
    .unwrap();

    std::fs::write(
        &m_path,
        r#"
#import "blk.h"

@implementation BlockRunner
+ (int32_t)applyTransform:(int32_t (^)(int32_t))fn toValue:(int32_t)x {
    return fn(x) + fn(x + 1);
}
+ (int32_t)combine:(int32_t (^)(int32_t, int32_t))fn a:(int32_t)a b:(int32_t)b {
    return fn(a, b);
}
@end
"#,
    )
    .unwrap();

    let mut cmd = Command::new("clang");
    cmd.arg("-shared")
        .arg("-O2")
        .arg("-fPIC")
        .arg("-fobjc-arc")
        .arg("-fblocks")
        .arg("-framework")
        .arg("Foundation");
    if let Some(sysroot) = dark_lang_clang_import::detect_sysroot() {
        cmd.arg("-isysroot").arg(sysroot);
    }
    let status = cmd.arg(&m_path).arg("-o").arg(&lib_path).status().unwrap();
    assert!(status.success(), "clang failed to compile libblk_objc.dylib");

    let inc_str = dir.to_string_lossy().replace('\\', "\\\\");
    let lib_str = lib_path.to_string_lossy().replace('\\', "\\\\");
    let src = format!(
        r#"
blk :: use @objc(
    "blk.h",
    include = "{inc_str}",
    lib = "{lib_str}",
    framework = "Foundation",
)

square :: fn(x: i32) -> i32 = x * x
weighted :: fn(a: i32, b: i32) -> i32 = a * 10 + b

main :: fn() -> i64 {{
    f1: fn.thin(i32) -> i32 = square
    f2: fn.thin(i32, i32) -> i32 = weighted
    // square(5) + square(6) = 25 + 36 = 61
    r1 := unsafe {{ blk.BlockRunner.applyTransform_toValue(f1, 5) }}
    // weighted(3, 9) = 39
    r2 := unsafe {{ blk.BlockRunner.combine_a_b(f2, 3, 9) }}
    return (r1 + r2).to(i64) // 100
}}
"#
    );
    assert_eq!(
        run_dark(&src, &[]).expect("ObjC block callback from Dark fn must run"),
        Value::Int(100)
    );
}
