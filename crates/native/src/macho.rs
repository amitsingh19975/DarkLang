//! A Mach-O relocatable object (`MH_OBJECT`) for arm64: code in `__TEXT,__text`, its symbols, the calls it makes by name, and DWARF in `__DWARF`. The system
//! linker takes it as it takes the object of any compiler.

use std::collections::HashMap;

use crate::debug::{Dwarf, DwarfSection};

/// A symbol the code defines (an offset into the code) or only names.
#[derive(Clone, Debug)]
pub struct Symbol {
    /// As the language names it (the underscore Mach-O puts in front is added).
    pub name: String,
    /// `Some(offset)` for a symbol the code defines; `None` for one defined elsewhere (a call of `puts`).
    pub offset: Option<u64>,
    pub external: bool,
}

/// How the instruction at `offset` refers to the symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocKind {
    /// `bl` / `b`: a 26 bit offset in words (`ARM64_RELOC_BRANCH26`).
    Branch26,
    /// `adrp`: the page of the symbol (`ARM64_RELOC_PAGE21`).
    Page21,
    /// The low 12 bits of the symbol's address in a `add` or `ldr` (`ARM64_RELOC_PAGEOFF12`).
    PageOff12,
}

#[derive(Clone, Debug)]
pub struct CodeReloc {
    pub offset: u64,
    pub symbol: String,
    pub kind: RelocKind,
}

#[derive(Clone, Debug, Default)]
pub struct Object {
    pub text: Vec<u8>,
    pub symbols: Vec<Symbol>,
    pub relocs: Vec<CodeReloc>,
    pub dwarf: Option<Dwarf>,
}

const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const MH_OBJECT: u32 = 1;
const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x02;
const LC_DYSYMTAB: u32 = 0x0b;
const LC_BUILD_VERSION: u32 = 0x32;
const S_REGULAR: u32 = 0;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const S_ATTR_DEBUG: u32 = 0x0200_0000;
const N_SECT: u8 = 0x0e;
const N_EXT: u8 = 0x01;
const ARM64_RELOC_UNSIGNED: u32 = 0;
const ARM64_RELOC_BRANCH26: u32 = 2;
const ARM64_RELOC_PAGE21: u32 = 3;
const ARM64_RELOC_PAGEOFF12: u32 = 4;

struct Section {
    name: &'static str,
    segment: &'static str,
    data: Vec<u8>,
    align: u32,
    flags: u32,
    relocs: Vec<[u8; 8]>,
}

fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn name16(out: &mut Vec<u8>, s: &str) {
    let mut bytes = [0u8; 16];
    bytes[..s.len()].copy_from_slice(s.as_bytes());
    out.extend_from_slice(&bytes);
}

/// A relocation entry: `r_address`, then the symbol (or section) number with pcrel, length, extern and type.
fn reloc(address: u32, symbol: u32, pcrel: bool, length: u32, external: bool, kind: u32) -> [u8; 8] {
    let word = (symbol & 0x00ff_ffff) | (u32::from(pcrel) << 24) | (length << 25) | (u32::from(external) << 27) | (kind << 28);
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&address.to_le_bytes());
    out[4..].copy_from_slice(&word.to_le_bytes());
    out
}

impl Object {
    /// The bytes of the file.
    pub fn write(&self) -> Vec<u8> {
        // the symbols: those the code defines (local ones first, as the symbol table is grouped), then those it only names
        let mut order: Vec<&Symbol> = Vec::new();
        order.extend(self.symbols.iter().filter(|s| s.offset.is_some() && !s.external));
        let defined_local = order.len();
        order.extend(self.symbols.iter().filter(|s| s.offset.is_some() && s.external));
        let defined_end = order.len();
        order.extend(self.symbols.iter().filter(|s| s.offset.is_none()));
        let index: HashMap<&str, u32> = order.iter().enumerate().map(|(i, s)| (s.name.as_str(), i as u32)).collect();

        let mut sections = vec![Section {
            name: "__text",
            segment: "__TEXT",
            data: self.text.clone(),
            align: 2,
            flags: S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            relocs: Vec::new(),
        }];
        for r in &self.relocs {
            let symbol = index.get(r.symbol.as_str()).copied().unwrap_or(0);
            let entry = match r.kind {
                RelocKind::Branch26 => reloc(r.offset as u32, symbol, true, 2, true, ARM64_RELOC_BRANCH26),
                RelocKind::Page21 => reloc(r.offset as u32, symbol, true, 2, true, ARM64_RELOC_PAGE21),
                RelocKind::PageOff12 => reloc(r.offset as u32, symbol, false, 2, true, ARM64_RELOC_PAGEOFF12),
            };
            sections[0].relocs.push(entry);
        }
        if let Some(dwarf) = &self.dwarf {
            // the addresses in the DWARF are offsets into `__text`, which is the first section (number 1) and starts at address 0
            let relocs_of = |which: DwarfSection| -> Vec<[u8; 8]> {
                dwarf.relocs.iter().filter(|r| r.section == which).map(|r| reloc(r.at, 1, false, 3, false, ARM64_RELOC_UNSIGNED)).collect()
            };
            let debug = |name: &'static str, data: &Vec<u8>, relocs: Vec<[u8; 8]>| Section {
                name,
                segment: "__DWARF",
                data: data.clone(),
                align: 0,
                flags: S_REGULAR | S_ATTR_DEBUG,
                relocs,
            };
            sections.push(debug("__debug_abbrev", &dwarf.abbrev, Vec::new()));
            sections.push(debug("__debug_info", &dwarf.info, relocs_of(DwarfSection::Info)));
            sections.push(debug("__debug_line", &dwarf.line, relocs_of(DwarfSection::Line)));
        }

        // the layout: the header and the commands, the contents of the sections, their relocations, the symbols, the strings
        let nsects = sections.len() as u32;
        let segment_size = 72 + 80 * nsects;
        let ncmds = 4;
        let commands_size = segment_size + 24 + 24 + 80;
        let mut offset = 32 + commands_size;
        let mut placed: Vec<(u32, u64, u32)> = Vec::new(); // file offset, address, relocation offset
        let mut address = 0u64;
        for s in &sections {
            let align = 1u32 << s.align;
            offset = offset.div_ceil(align) * align;
            address = address.div_ceil(u64::from(align)) * u64::from(align);
            placed.push((offset, address, 0));
            offset += s.data.len() as u32;
            address += s.data.len() as u64;
        }
        let total = address;
        let contents_end = offset;
        offset = offset.div_ceil(4) * 4;
        for (i, s) in sections.iter().enumerate() {
            placed[i].2 = offset;
            offset += 8 * s.relocs.len() as u32;
        }
        let symtab_at = offset.div_ceil(8) * 8;

        // the string table starts with a space and a NUL, as the system's tools write it
        let mut strings: Vec<u8> = vec![b' ', 0];
        let mut nlist: Vec<u8> = Vec::new();
        for s in &order {
            let strx = strings.len() as u32;
            strings.push(b'_');
            strings.extend_from_slice(s.name.as_bytes());
            strings.push(0);
            put32(&mut nlist, strx);
            match s.offset {
                Some(o) => {
                    nlist.push(N_SECT | if s.external { N_EXT } else { 0 });
                    nlist.push(1);
                    nlist.extend_from_slice(&0u16.to_le_bytes());
                    put64(&mut nlist, o);
                }
                None => {
                    nlist.push(N_EXT);
                    nlist.push(0);
                    nlist.extend_from_slice(&0u16.to_le_bytes());
                    put64(&mut nlist, 0);
                }
            }
        }
        let strtab_at = symtab_at + nlist.len() as u32;

        let mut out: Vec<u8> = Vec::new();
        put32(&mut out, MH_MAGIC_64);
        put32(&mut out, CPU_TYPE_ARM64);
        put32(&mut out, 0);
        put32(&mut out, MH_OBJECT);
        put32(&mut out, ncmds);
        put32(&mut out, commands_size);
        put32(&mut out, 0);
        put32(&mut out, 0);
        // the segment holds every section
        put32(&mut out, LC_SEGMENT_64);
        put32(&mut out, segment_size);
        name16(&mut out, "");
        put64(&mut out, 0);
        put64(&mut out, total);
        put64(&mut out, u64::from(placed[0].0));
        put64(&mut out, u64::from(contents_end - placed[0].0));
        put32(&mut out, 7);
        put32(&mut out, 7);
        put32(&mut out, nsects);
        put32(&mut out, 0);
        for (s, &(file, addr, relocs)) in sections.iter().zip(&placed) {
            name16(&mut out, s.name);
            name16(&mut out, s.segment);
            put64(&mut out, addr);
            put64(&mut out, s.data.len() as u64);
            put32(&mut out, file);
            put32(&mut out, s.align);
            put32(&mut out, if s.relocs.is_empty() { 0 } else { relocs });
            put32(&mut out, s.relocs.len() as u32);
            put32(&mut out, s.flags);
            put32(&mut out, 0);
            put32(&mut out, 0);
            put32(&mut out, 0);
        }
        // the build version: macOS, from 11.0
        put32(&mut out, LC_BUILD_VERSION);
        put32(&mut out, 24);
        put32(&mut out, 1);
        put32(&mut out, 11 << 16);
        put32(&mut out, 0);
        put32(&mut out, 0);
        put32(&mut out, LC_SYMTAB);
        put32(&mut out, 24);
        put32(&mut out, symtab_at);
        put32(&mut out, order.len() as u32);
        put32(&mut out, strtab_at);
        put32(&mut out, strings.len() as u32);
        // which symbols are local, defined here and external, and undefined
        put32(&mut out, LC_DYSYMTAB);
        put32(&mut out, 80);
        put32(&mut out, 0);
        put32(&mut out, defined_local as u32);
        put32(&mut out, defined_local as u32);
        put32(&mut out, (defined_end - defined_local) as u32);
        put32(&mut out, defined_end as u32);
        put32(&mut out, (order.len() - defined_end) as u32);
        for _ in 0..12 {
            put32(&mut out, 0);
        }
        debug_assert_eq!(out.len() as u32, 32 + commands_size);

        for (s, &(file, _, _)) in sections.iter().zip(&placed) {
            out.resize(file as usize, 0);
            out.extend_from_slice(&s.data);
        }
        out.resize(placed[0].2 as usize, 0);
        for s in &sections {
            for r in &s.relocs {
                out.extend_from_slice(r);
            }
        }
        out.resize(symtab_at as usize, 0);
        out.extend_from_slice(&nlist);
        out.extend_from_slice(&strings);
        out
    }
}
