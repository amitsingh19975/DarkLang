//! What a debugger needs, and DWARF 5 to say it.
//!
//! An emitter fills a [`DebugInfo`] while it writes code: for each function where it starts and how long it is, the line of each instruction, and where each
//! variable lives (an offset from the frame pointer: the emitter gives every named value a home in the frame, so one location holds for the whole function).
//! [`DebugInfo::dwarf`] writes it as the three sections `__debug_abbrev`, `__debug_info` and `__debug_line`. Strings are written in place, so there is no string
//! section to relocate.
//!
//! The only addresses in the sections are the start of the code of the unit and of each function, and the start of each line sequence. Each is written as an
//! offset into the code and recorded in [`Dwarf::relocs`] for the object writer to make a relocation of (the linker moves the code).

/// The position in the code of a function, and how long it is.
pub type CodeOffset = u64;

/// How a base type is encoded (`DW_ATE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Bool,
    Float,
    Signed,
    Unsigned,
}

/// The index of a type in [`DebugInfo::types`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeRef(pub usize);

#[derive(Clone, Debug)]
pub enum DType {
    Base { name: String, bytes: u8, encoding: Encoding },
    /// `None` is a pointer to nothing in particular (`void *`).
    Pointer { to: Option<TypeRef> },
    Struct { name: String, bytes: u64, fields: Vec<Field> },
}

#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub ty: TypeRef,
    pub offset: u64,
}

/// Where a variable is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// In memory at this offset from the frame pointer (`x29` on aarch64): `[x29 + offset]`.
    Frame(i64),
    /// In this register (the DWARF number of it: `x0` is 0 on aarch64).
    Register(u16),
}

#[derive(Clone, Debug)]
pub struct Variable {
    pub name: String,
    pub ty: TypeRef,
    pub location: Location,
}

/// One row of a function's line table: from this offset in the function, until the next row, the code is for this place in the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineRow {
    /// The offset from the start of the function; a multiple of the size of an instruction.
    pub offset: u64,
    pub file: u32,
    pub line: u32,
    pub column: u32,
    /// A place a debugger may stop at (the first instruction of a statement), not only a place the code passes through.
    pub is_stmt: bool,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub offset: CodeOffset,
    pub size: u64,
    pub file: u32,
    pub line: u32,
    pub params: Vec<Variable>,
    pub locals: Vec<Variable>,
    pub lines: Vec<LineRow>,
    /// Whether other objects can name it.
    pub external: bool,
    /// What it returns (`None`: nothing).
    pub returns: Option<TypeRef>,
}

#[derive(Clone, Debug)]
pub struct File {
    pub directory: String,
    pub name: String,
}

#[derive(Clone, Debug, Default)]
pub struct DebugInfo {
    pub producer: String,
    /// The directory the program was compiled in (what relative names are relative to).
    pub comp_dir: String,
    /// The source files; the first is the one the unit is named for.
    pub files: Vec<File>,
    pub types: Vec<DType>,
    pub functions: Vec<Function>,
    /// The size of the code (`low_pc` to `high_pc` of the unit).
    pub code_size: u64,
}

/// Which section of the object an address is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DwarfSection {
    Info,
    Line,
}

/// An 8 byte address in a section, written as an offset into the code, which the linker is to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reloc {
    pub section: DwarfSection,
    pub at: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Dwarf {
    pub abbrev: Vec<u8>,
    pub info: Vec<u8>,
    pub line: Vec<u8>,
    pub relocs: Vec<Reloc>,
}

// ---- the DWARF constants used ----

const DW_TAG_FORMAL_PARAMETER: u8 = 0x05;
const DW_TAG_MEMBER: u8 = 0x0d;
const DW_TAG_POINTER_TYPE: u8 = 0x0f;
const DW_TAG_COMPILE_UNIT: u8 = 0x11;
const DW_TAG_STRUCTURE_TYPE: u8 = 0x13;
const DW_TAG_BASE_TYPE: u8 = 0x24;
const DW_TAG_SUBPROGRAM: u8 = 0x2e;
const DW_TAG_VARIABLE: u8 = 0x34;

const DW_AT_LOCATION: u8 = 0x02;
const DW_AT_NAME: u8 = 0x03;
const DW_AT_BYTE_SIZE: u8 = 0x0b;
const DW_AT_STMT_LIST: u8 = 0x10;
const DW_AT_LOW_PC: u8 = 0x11;
const DW_AT_HIGH_PC: u8 = 0x12;
const DW_AT_LANGUAGE: u8 = 0x13;
const DW_AT_COMP_DIR: u8 = 0x1b;
const DW_AT_PRODUCER: u8 = 0x25;
const DW_AT_DATA_MEMBER_LOCATION: u8 = 0x38;
const DW_AT_DECL_FILE: u8 = 0x3a;
const DW_AT_DECL_LINE: u8 = 0x3b;
const DW_AT_EXTERNAL: u8 = 0x3f;
const DW_AT_ENCODING: u8 = 0x3e;
const DW_AT_FRAME_BASE: u8 = 0x40;
const DW_AT_TYPE: u8 = 0x49;

const DW_FORM_ADDR: u8 = 0x01;
const DW_FORM_DATA2: u8 = 0x05;
const DW_FORM_DATA8: u8 = 0x07;
const DW_FORM_STRING: u8 = 0x08;
const DW_FORM_DATA1: u8 = 0x0b;
const DW_FORM_UDATA: u8 = 0x0f;
const DW_FORM_REF4: u8 = 0x13;
const DW_FORM_SEC_OFFSET: u8 = 0x17;
const DW_FORM_EXPRLOC: u8 = 0x18;
const DW_FORM_FLAG_PRESENT: u8 = 0x19;

const DW_OP_FBREG: u8 = 0x91;
const DW_OP_REG0: u8 = 0x50;
const DW_OP_REGX: u8 = 0x90;
/// `x29`, the frame pointer.
const DW_OP_REG29: u8 = 0x50 + 29;

/// `DW_LANG_C11`: a language a debugger knows how to print the variables of.
const DW_LANG_C11: u16 = 0x1d;

/// The abbreviations of the unit: the shapes of entry it uses. Each is (code, tag, has children, attributes).
const ABBREVS: &[(u8, u8, bool, &[(u8, u8)])] = &[
    (
        1,
        DW_TAG_COMPILE_UNIT,
        true,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRING),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_COMP_DIR, DW_FORM_STRING),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
        ],
    ),
    (2, DW_TAG_BASE_TYPE, false, &[(DW_AT_NAME, DW_FORM_STRING), (DW_AT_ENCODING, DW_FORM_DATA1), (DW_AT_BYTE_SIZE, DW_FORM_DATA1)]),
    (3, DW_TAG_POINTER_TYPE, false, &[(DW_AT_BYTE_SIZE, DW_FORM_DATA1), (DW_AT_TYPE, DW_FORM_REF4)]),
    (4, DW_TAG_POINTER_TYPE, false, &[(DW_AT_BYTE_SIZE, DW_FORM_DATA1)]),
    (5, DW_TAG_STRUCTURE_TYPE, true, &[(DW_AT_NAME, DW_FORM_STRING), (DW_AT_BYTE_SIZE, DW_FORM_UDATA)]),
    (6, DW_TAG_MEMBER, false, &[(DW_AT_NAME, DW_FORM_STRING), (DW_AT_TYPE, DW_FORM_REF4), (DW_AT_DATA_MEMBER_LOCATION, DW_FORM_UDATA)]),
    (
        7,
        DW_TAG_SUBPROGRAM,
        true,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
            (DW_AT_TYPE, DW_FORM_REF4),
        ],
    ),
    (
        8,
        DW_TAG_SUBPROGRAM,
        true,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_EXTERNAL, DW_FORM_FLAG_PRESENT),
        ],
    ),
    (9, DW_TAG_FORMAL_PARAMETER, false, &[(DW_AT_NAME, DW_FORM_STRING), (DW_AT_TYPE, DW_FORM_REF4), (DW_AT_LOCATION, DW_FORM_EXPRLOC)]),
    (10, DW_TAG_VARIABLE, false, &[(DW_AT_NAME, DW_FORM_STRING), (DW_AT_TYPE, DW_FORM_REF4), (DW_AT_LOCATION, DW_FORM_EXPRLOC)]),
    // a function that is not external: the same without the flag
    (
        11,
        DW_TAG_SUBPROGRAM,
        true,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
            (DW_AT_TYPE, DW_FORM_REF4),
        ],
    ),
    (
        12,
        DW_TAG_SUBPROGRAM,
        true,
        &[
            (DW_AT_NAME, DW_FORM_STRING),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
            (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
            (DW_AT_DECL_FILE, DW_FORM_UDATA),
            (DW_AT_DECL_LINE, DW_FORM_UDATA),
        ],
    ),
];

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && byte & 0x40 == 0) || (v == -1 && byte & 0x40 != 0);
        if done {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn cstr(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
    out.push(0);
}

fn u32_at(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn abbrev_section() -> Vec<u8> {
    let mut out = Vec::new();
    for &(code, tag, children, attrs) in ABBREVS {
        uleb(&mut out, u64::from(code));
        uleb(&mut out, u64::from(tag));
        out.push(u8::from(children));
        for &(at, form) in attrs {
            uleb(&mut out, u64::from(at));
            uleb(&mut out, u64::from(form));
        }
        out.extend_from_slice(&[0, 0]);
    }
    out.push(0);
    out
}

/// The expression for a location: where to find the variable, relative to the frame base (`x29`).
fn location_expr(location: Location) -> Vec<u8> {
    let mut e = Vec::new();
    match location {
        Location::Frame(offset) => {
            e.push(DW_OP_FBREG);
            sleb(&mut e, offset);
        }
        Location::Register(r) if r < 32 => e.push(DW_OP_REG0 + r as u8),
        Location::Register(r) => {
            e.push(DW_OP_REGX);
            uleb(&mut e, u64::from(r));
        }
    }
    e
}

impl DebugInfo {
    /// The DWARF 5 sections of this unit.
    pub fn dwarf(&self) -> Dwarf {
        let mut relocs = Vec::new();
        let line = self.line_section(&mut relocs);
        let info = self.info_section(&mut relocs);
        Dwarf { abbrev: abbrev_section(), info, line, relocs }
    }

    fn info_section(&self, relocs: &mut Vec<Reloc>) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        // unit_length (patched), version, unit_type (DW_UT_compile), address_size, debug_abbrev_offset
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&5u16.to_le_bytes());
        out.push(1);
        out.push(8);
        out.extend_from_slice(&0u32.to_le_bytes());
        // the unit
        uleb(&mut out, 1);
        cstr(&mut out, &self.producer);
        out.extend_from_slice(&DW_LANG_C11.to_le_bytes());
        cstr(&mut out, self.files.first().map_or("", |f| f.name.as_str()));
        cstr(&mut out, &self.comp_dir);
        out.extend_from_slice(&0u32.to_le_bytes());
        relocs.push(Reloc { section: DwarfSection::Info, at: out.len() as u32 });
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&self.code_size.to_le_bytes());

        // the types first (every other entry may refer to one), and where each is (a reference is an offset from the start of the unit)
        let mut at = vec![0u32; self.types.len()];
        let mut fixups: Vec<(usize, TypeRef)> = Vec::new();
        for (i, ty) in self.types.iter().enumerate() {
            at[i] = out.len() as u32;
            match ty {
                DType::Base { name, bytes, encoding } => {
                    uleb(&mut out, 2);
                    cstr(&mut out, name);
                    out.push(match encoding {
                        Encoding::Bool => 2,
                        Encoding::Float => 4,
                        Encoding::Signed => 5,
                        Encoding::Unsigned => 7,
                    });
                    out.push(*bytes);
                }
                DType::Pointer { to: Some(to) } => {
                    uleb(&mut out, 3);
                    out.push(8);
                    fixups.push((out.len(), *to));
                    out.extend_from_slice(&[0; 4]);
                }
                DType::Pointer { to: None } => {
                    uleb(&mut out, 4);
                    out.push(8);
                }
                DType::Struct { name, bytes, fields } => {
                    uleb(&mut out, 5);
                    cstr(&mut out, name);
                    uleb(&mut out, *bytes);
                    for f in fields {
                        uleb(&mut out, 6);
                        cstr(&mut out, &f.name);
                        fixups.push((out.len(), f.ty));
                        out.extend_from_slice(&[0; 4]);
                        uleb(&mut out, f.offset);
                    }
                    out.push(0);
                }
            }
        }
        for (place, ty) in fixups {
            u32_at(&mut out, place, at[ty.0]);
        }

        for f in &self.functions {
            let code = match (f.external, f.returns.is_some()) {
                (true, true) => 7,
                (true, false) => 8,
                (false, true) => 11,
                (false, false) => 12,
            };
            uleb(&mut out, code);
            cstr(&mut out, &f.name);
            relocs.push(Reloc { section: DwarfSection::Info, at: out.len() as u32 });
            out.extend_from_slice(&f.offset.to_le_bytes());
            out.extend_from_slice(&f.size.to_le_bytes());
            // the frame base: the frame pointer
            uleb(&mut out, 1);
            out.push(DW_OP_REG29);
            uleb(&mut out, u64::from(f.file));
            uleb(&mut out, u64::from(f.line));
            if let Some(ty) = f.returns {
                out.extend_from_slice(&at[ty.0].to_le_bytes());
            }
            for (code, v) in f.params.iter().map(|v| (9, v)).chain(f.locals.iter().map(|v| (10, v))) {
                uleb(&mut out, code);
                cstr(&mut out, &v.name);
                out.extend_from_slice(&at[v.ty.0].to_le_bytes());
                let expr = location_expr(v.location);
                uleb(&mut out, expr.len() as u64);
                out.extend_from_slice(&expr);
            }
            out.push(0);
        }
        out.push(0);
        let length = (out.len() - 4) as u32;
        u32_at(&mut out, 0, length);
        out
    }

    /// The line number program: one sequence for each function, which is how a function that moves (the linker places it) keeps its lines.
    fn line_section(&self, relocs: &mut Vec<Reloc>) -> Vec<u8> {
        // the standard opcodes
        const ADVANCE_PC: u8 = 2;
        const ADVANCE_LINE: u8 = 3;
        const SET_FILE: u8 = 4;
        const SET_COLUMN: u8 = 5;
        const NEGATE_STMT: u8 = 6;
        const COPY: u8 = 1;
        const OPCODE_BASE: u8 = 13;
        // an instruction is 4 bytes on aarch64, and the offsets in the table count instructions
        const MIN_INSTRUCTION: u8 = 4;

        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(&[0; 4]); // unit_length
        out.extend_from_slice(&5u16.to_le_bytes());
        out.push(8); // address_size
        out.push(0); // segment_selector_size
        let header_length_at = out.len();
        out.extend_from_slice(&[0; 4]);
        let after_header_length = out.len();
        out.push(MIN_INSTRUCTION);
        out.push(1); // maximum_operations_per_instruction
        out.push(1); // default_is_stmt
        out.push(0xfb); // line_base = -5
        out.push(14); // line_range
        out.push(OPCODE_BASE);
        out.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
        // directories: a path as a string
        out.push(1);
        uleb(&mut out, 1); // DW_LNCT_path
        uleb(&mut out, u64::from(DW_FORM_STRING));
        let mut directories: Vec<&str> = vec![self.comp_dir.as_str()];
        for f in &self.files {
            if !directories.contains(&f.directory.as_str()) {
                directories.push(&f.directory);
            }
        }
        uleb(&mut out, directories.len() as u64);
        for d in &directories {
            cstr(&mut out, d);
        }
        // files: a path and the index of its directory (file 0 is the file of the unit, as DWARF 5 has it)
        out.push(2);
        uleb(&mut out, 1);
        uleb(&mut out, u64::from(DW_FORM_STRING));
        uleb(&mut out, 2); // DW_LNCT_directory_index
        uleb(&mut out, u64::from(DW_FORM_UDATA));
        uleb(&mut out, self.files.len() as u64);
        for f in &self.files {
            cstr(&mut out, &f.name);
            uleb(&mut out, directories.iter().position(|d| *d == f.directory).unwrap_or(0) as u64);
        }
        let header_length = (out.len() - after_header_length) as u32;
        u32_at(&mut out, header_length_at, header_length);

        for f in &self.functions {
            if f.lines.is_empty() {
                continue;
            }
            // DW_LNE_set_address
            out.extend_from_slice(&[0, 9, 2]);
            relocs.push(Reloc { section: DwarfSection::Line, at: out.len() as u32 });
            out.extend_from_slice(&f.offset.to_le_bytes());
            let (mut file, mut line, mut stmt, mut offset) = (1i64, 1i64, true, 0u64);
            for row in &f.lines {
                if row.offset > offset {
                    out.push(ADVANCE_PC);
                    uleb(&mut out, (row.offset - offset) / u64::from(MIN_INSTRUCTION));
                    offset = row.offset;
                }
                if i64::from(row.file) != file {
                    out.push(SET_FILE);
                    uleb(&mut out, u64::from(row.file));
                    file = i64::from(row.file);
                }
                if i64::from(row.line) != line {
                    out.push(ADVANCE_LINE);
                    sleb(&mut out, i64::from(row.line) - line);
                    line = i64::from(row.line);
                }
                out.push(SET_COLUMN);
                uleb(&mut out, u64::from(row.column));
                if row.is_stmt != stmt {
                    out.push(NEGATE_STMT);
                    stmt = row.is_stmt;
                }
                out.push(COPY);
            }
            if f.size > offset {
                out.push(ADVANCE_PC);
                uleb(&mut out, (f.size - offset) / u64::from(MIN_INSTRUCTION));
            }
            // DW_LNE_end_sequence
            out.extend_from_slice(&[0, 1, 1]);
        }
        let length = (out.len() - 4) as u32;
        u32_at(&mut out, 0, length);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128() {
        let mut v = Vec::new();
        uleb(&mut v, 624485);
        assert_eq!(v, [0xe5, 0x8e, 0x26]);
        let mut v = Vec::new();
        sleb(&mut v, -123456);
        assert_eq!(v, [0xc0, 0xbb, 0x78]);
        let mut v = Vec::new();
        sleb(&mut v, -4);
        assert_eq!(v, [0x7c]);
    }
}
