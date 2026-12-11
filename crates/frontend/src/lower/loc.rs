//! `Loc` at run time (frontend-stacktrace.md): a 4-byte index into static tables of the places a program names. A table is
//! emitted only when the program reads that part of a `Loc`, so one that is only passed around costs nothing.

use dark_lang_adt::map::FastMap;
use dark_lang_dil::builder::prelude::*;
use dark_lang_dil::parser::ir::ids::TypeId as IrType;
use dark_lang_dil::parser::ir::layout::layout_for;
use dark_lang_dil::vm::memory::put_uint;

use super::constant::slice_header;
use super::{FnCx, Lowerer};
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::NodeId;

/// Bytes of an entry of the position table: the line, then the column.
const POSITION: u64 = 8;

/// The places the module's `Loc`s name, and which tables are read.
#[derive(Default)]
pub(crate) struct Locs {
    /// File, line and column, in the order of the indices.
    places: Vec<(FileId, u32, u32)>,
    ids: FastMap<(FileId, u32, u32), u32>,
    positions_read: bool,
    /// The IR type of `str`, once a file name is read.
    names: Option<IrType>,
}

impl Locs {
    fn index(&mut self, place: (FileId, u32, u32)) -> u32 {
        let next = self.places.len() as u32;
        let id = *self.ids.entry(place).or_insert(next);
        if id == next {
            self.places.push(place);
        }
        id
    }
}

fn positions_symbol(module: u32) -> String {
    format!("loc$at${module}")
}

fn names_symbol(module: u32) -> String {
    format!("loc$file${module}")
}

impl FnCx<'_> {
    /// The index of the `Loc` of `token` in `file`.
    pub(super) fn loc_index(&mut self, lw: &mut Lowerer, file: FileId, token: dark_lang_common::lexer::token_buffer::TokenIndex) -> u32 {
        let lexed = self.s.sources.lexed(file);
        let line = lexed.get_line_number_from_token_index(token) as u32 + 1;
        let col = (lexed.get_column_number(token) as u32).max(1);
        lw.locs.index((file, line, col))
    }

    /// Whether `f` reads a part of a `Loc` (`file`, `line`, `col`).
    pub(super) fn is_loc_reader(&self, f: EntityId) -> bool {
        let wk = &self.s.well_known;
        [wk.loc_file, wk.loc_line, wk.loc_col].contains(&Some(f))
    }

    /// `loc.file()`, `loc.line()`, `loc.col()` at run time: a load from the table.
    pub(super) fn read_loc(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        n: NodeId,
        f: EntityId,
        loc: Value,
        result: TypeId,
    ) -> Result<Option<Value>, String> {
        let ir = self.ir(lw, n, result)?.ok_or_else(|| self.not_yet(n, "a `Loc` part of no type"))?;
        let (symbol, stride, field) = if Some(f) == self.s.well_known.loc_file {
            let size = layout_for(self.s.rules, self.s.vm.context(), ir.ir())
                .ok_or_else(|| self.not_yet(n, "a `str` with no layout"))?
                .size;
            lw.locs.names = Some(ir.ir());
            (names_symbol(lw.module), size, 0)
        } else {
            lw.locs.positions_read = true;
            let field = if Some(f) == self.s.well_known.loc_col { 4 } else { 0 };
            (positions_symbol(lw.module), POSITION, field)
        };
        let ptr = b.ptr();
        let i64_ty = b.i64();
        let i8_ty = b.i8();
        let first = |out: Values| out.iter().next().copied();
        let base = first(b.op("llvm.mlir.addressof").attr("global_name", Attr::sym(&symbol)).result(ptr).build());
        let index = first(b.op("arith.extui").operand(loc).result(i64_ty).build());
        let (Some(base), Some(index)) = (base, index) else {
            return Err(self.not_yet(n, "reading a `Loc`"));
        };
        let size = b.const_int(i64_ty, i128::from(stride));
        let field = b.const_int(i64_ty, i128::from(field));
        let offset = b.muli(index, size);
        let offset = b.addi(offset, field);
        let at = first(
            b.op("llvm.getelementptr")
                .operand(base)
                .operand(offset)
                .result(ptr)
                .attr("elem_type", Attr::ty(i8_ty))
                // (the index is the operand)
                .attr("rawConstantIndices", Attr::List(vec![Attr::Int(i64::from(i32::MIN).into())]))
                .build(),
        );
        let Some(at) = at else {
            return Err(self.not_yet(n, "reading a `Loc`"));
        };
        Ok(first(b.op("llvm.load").operand(at).result(ir).build()))
    }
}

/// Adds the tables the module reads, once every function is lowered.
pub(super) fn emit(s: &Session, lw: &mut Lowerer) -> Result<(), String> {
    let little = s.build.target.is_little_endian();
    let locs = std::mem::take(&mut lw.locs);
    if locs.positions_read {
        let mut bytes = vec![0u8; locs.places.len() * POSITION as usize];
        for (entry, &(_, line, col)) in bytes.chunks_mut(POSITION as usize).zip(&locs.places) {
            put_uint(&mut entry[..4], u128::from(line), little);
            put_uint(&mut entry[4..], u128::from(col), little);
        }
        lw.add_named_global(positions_symbol(lw.module), bytes, 4, Vec::new());
    }
    if let Some(str_ir) = locs.names {
        let size = layout_for(s.rules, s.vm.context(), str_ir).ok_or("a `str` with no layout")?.size as usize;
        let mut bytes = vec![0u8; locs.places.len() * size];
        let mut relocs = Vec::new();
        for (i, &(file, ..)) in locs.places.iter().enumerate() {
            let path = s.sources.get(file).text.id().as_bytes().to_vec();
            let len = path.len();
            // (each name once, whatever number of places are in the file)
            let name = lw.intern_string(&path);
            slice_header(s, str_ir, &mut bytes, &mut relocs, i * size, Some(name), len)?;
        }
        lw.add_named_global(names_symbol(lw.module), bytes, 8, relocs);
    }
    Ok(())
}
