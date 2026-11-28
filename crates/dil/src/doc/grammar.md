# Grammar

One grammar for the whole language. `X*` zero or more, `X+` one or more, `X?` optional, `A | B`
alternatives, `'x'` a token. Names in `<angle>` are owned by a dialect, which parses them itself.

Comments are whitespace: `// to the end of the line` (consecutive lines with the same prefix are one
comment) and `/* … */`, which may span lines and nest. An unterminated `/*` is an error that runs to
the end of the file.

```text
file          ::= item*
item          ::= attr-alias | type-alias | operation | ';'

attr-alias    ::= '#' name '=' attribute ';'?
type-alias    ::= '!' name '=' type ';'?
name          ::= identifier ('.' (identifier | integer))* | integer | string

attribute     ::= literal (':' type)?
                | '{' (key ('=' attribute)?) % ',' '}'          dictionary
                | '[' attribute % ',' ']'                      list
                | type
                | symbol
                | '#' name                                     alias
                | '#' dialect-name '<' <dialect body> '>'
                | 'unit' | 'dense' '<' attribute % ',' '>' (':' type)?
                | 'dense_resource' '<' ... '>' (':' type)? | 'sparse' '<' ... '>' (':' type)?
                | 'loc' '(' location ')'
literal       ::= ('-' | '+')? (integer | float) | string | char | 'true' | 'false'
key           ::= name | string | literal
symbol        ::= '@' (identifier | string) ('::' '@' (identifier | string))*

type          ::= identifier                                    builtin scalar: i32, f32, index
                | identifier '<' shape-or-type (',' attribute)* '>'   tensor, memref, vector
                | ('complex' | 'tuple') '<' type % ',' '>'
                | 'tuple' '<' layout-words? type % ',' '>'
                | 'struct' '<' layout-words? (identifier ':' type) % ',' '>'   named fields
layout-words  ::= ('reorder' | 'packed') ','  |  '[' ('reorder' | 'packed') % ',' ']' ','
                | '(' type % ',' ')' '->' (type | '(' type % ',' ')')   function type
                | '@' name generic-args?                          application of a `type.def` symbol
                | '!' name                                      dialect type or alias
                | '!' dialect-name '<' <dialect body> '>'
shape-or-type ::= dimension-run | type
dimension-run ::= glued tokens like  4x8xf32  4x?xf32  *xf32  [4]xf32  2x[4]xf32  2x!d.t<1>

operation     ::= (result-list '=')? (generic-op | custom-op) loc?
result-list   ::= result % ','
result        ::= '%' (identifier | integer) (':' integer)?
value         ::= '%' (identifier | integer) ('#' integer)?

generic-op    ::= string '(' value % ',' ')' successors? properties? regions? attrs?
                  ':' type
successors    ::= '[' successor % ',' ']'
successor     ::= '^' (identifier | integer) ('(' (value % ',' (':' type % ',')?)? ')')?
properties    ::= '<' '{' ... '}' '>'
regions       ::= '(' region % ',' ')'
attrs         ::= '{' ... '}'
switch-case   ::= ('default' | integer) ':' successor
where-clause  ::= 'where' (identifier '=' type) % ','
trait-def     ::= 'type.trait' symbol '=' identifier % ','
custom-op     ::= dotted-name <dialect syntax>      or the builtin  'module' ('@'name)? ('attributes' attrs)? region

type-param     ::= '!gen.t<' integer (':' trait)? '>'           a type parameter: its position and bound (`type` when none)
value-param    ::= '#gen.v<' integer (':' type)? '>'            a value parameter (an `index` when no type), also a dimension
generic-args   ::= '<' (attribute | '@' name generic-args?) % ',' '>'   after a symbol reference

region        ::= '{' block* '}'
block         ::= ('^' (identifier | integer) ('(' (value ':' type) % ',' ')')? ':')? operation*
location      ::= 'unknown' | string | string ':' integer ':' integer | string '(' location ')'
                | 'callsite' '(' location 'at' location ')'
                | 'fused' ('<' attribute '>')? '[' location % ',' ']' | '#' name
loc           ::= 'loc' '(' location ')'

asm-op        ::= 'asm.block' arch clause* region-asm
clause        ::= 'ins' '(' binding % ',' ')' | 'outs' '(' binding % ',' ')'
                | 'clobbers' 'exact'? '(' register % ',' ')'
                | 'volatile' | 'pure' | 'readonly' | 'attributes' attrs
binding       ::= register-spec '=' value        (ins)    |  register-spec ':' type   (outs)
register-spec ::= register | class '$' name
asm-body      ::= '{' (label | directive | raw-inst | instruction | ';')* '}'
                  statements end at a newline or ';'
instruction   ::= ('@' '!'? register)? prefix* mnemonic (operand % ',')?
operand       ::= register | '#'? immediate | symbolic-imm | shift | memory
                | '{' register ('-' register)? % ',' '}' | label-ref | symbol
memory        ::= '[' component % ',' ']' '!'? (':' type)?  |  immediate '(' register ')'
component     ::= expression over registers and integers with + - *   |  shift
raw-inst      ::= '.inst' integer % ','
```

An attribute dictionary, region or asm body written `{ ... }` is told apart by its contents (see
[`operations`](crate::doc::operations)); `#{ ... }` is always a dictionary.
