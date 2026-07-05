use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect, ParseContext},
        state::{Parser, State},
    },
};

use super::{TypeDialect, TypeOp};

impl IrCstParser for TypeDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::Op => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl TypeDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = TypeOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // Ops with NO attr dict — type argument comes directly after op name.
            //   type.sizeof !T
            //   type.alignof !T
            //   type.bitwidth !T
            //   type.num_fields !T
            //   type.generic_argc !T
            //   type.param_count !fn<...>
            //   type.ret_type !fn<...>
            //   type.is_variadic !fn<...>
            //   type.pointee !ptr<!T>
            //   type.id !T
            //   type.is_int !T    type.is_float !T
            //   type.is_ptr !T    type.is_func !T
            //   type.is_generic !T  type.is_concrete !T
            //   type.const !i32     — materialize a type literal as a !type value
            TypeOp::Const
            | TypeOp::Sizeof
            | TypeOp::Alignof
            | TypeOp::Bitwidth
            | TypeOp::NumFields
            | TypeOp::GenericArgc
            | TypeOp::ParamCount
            | TypeOp::RetType
            | TypeOp::IsVariadic
            | TypeOp::Pointee
            | TypeOp::Id
            | TypeOp::IsInt
            | TypeOp::IsFloat
            | TypeOp::IsPtr
            | TypeOp::IsFunc
            | TypeOp::IsGeneric
            | TypeOp::IsConcrete => {
                p.parse_native(State::Type, e);
                self.parse_tail(p, false, false, e);
            }

            // Ops WITH an attr dict — attrs carry the key (field name / index),
            // type arg follows the dict.
            //   type.field_offset #{field: "x"} !S
            //   type.field_type   #{field: "x"} !S
            //   type.field_type_at #{index: 0}  !S
            //   type.generic_arg  #{index: 0}   !T
            //   type.param_type   #{index: 0}   !fn<...>
            TypeOp::FieldOffset
            | TypeOp::FieldType
            | TypeOp::FieldTypeAt
            | TypeOp::GenericArg
            | TypeOp::ParamType => {
                self.parse_tail(p, false, false, e); // consume attr dict
                p.parse_native(State::Type, e);      // then the type
            }

            // Two-type comparator ops — parse both types consecutively.
            //   type.eq !T !U
            //   type.neq !T !U
            //   type.is_subtype !T !U
            TypeOp::Eq | TypeOp::Neq | TypeOp::IsSubtype => {
                p.parse_native(State::Type, e); // !T
                p.parse_native(State::Type, e); // !U
                self.parse_tail(p, false, false, e);
            }

            // type.is_invocable !T           — one-type: is T callable at all?
            // type.is_invocable !T !tuple<…>  — two-type: callable with those args?
            // Second type is optional; presence detected by `!` (ExclamationMark / Bang).
            TypeOp::IsInvocable => {
                p.parse_native(State::Type, e); // !T (required)
                // Peek: if next token starts a type (i.e. `!`), parse second type.
                if p.at(IrTokenKind::Bang) {
                    p.parse_native(State::Type, e); // !ArgsTuple (optional)
                }
                self.parse_tail(p, false, false, e);
            }

            // type.for #{over: "fields"} !MyStruct { ^body(...): ... }
            // Attr dict carries the `over` key; type arg follows; region last.
            TypeOp::For => {
                self.parse_tail(p, false, false, e); // attr dict (#{over: "..."})
                p.parse_native(State::Type, e);      // !T
                self.parse_tail(p, false, true, e);  // region body
            }

            // type.yield  — bare terminator, no operands, no type sig.
            TypeOp::Yield => {
                self.parse_tail(p, false, false, e);
            }
        }

        true
    }
}
