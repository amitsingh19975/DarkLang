" Vim syntax: Dark (.dk). Fallback highlighting; dark-lsp semantic tokens layer on top.
if exists("b:current_syntax")
  finish
endif

syn case match

syn keyword darkKeyword fn struct enum union trait extend use using return break continue defer
syn keyword darkKeyword if else for while loop match in inout out move where unsafe some is within from rewrite
syn keyword darkBoolean true false
syn keyword darkType bool str char type usize isize bf16 never
syn match darkType "\<[iu]\d\+\%(x\d\+\)\?\>"
syn match darkType "\<\%(bf16\|f\%(16\|32\|64\|128\)\)\%(x\d\+\)\?\>"
syn match darkType "\<boolx\d\+\>"
syn match darkConstType "\<[A-Z][A-Za-z0-9_]*\>"

syn match darkAttribute "@[A-Za-z_][A-Za-z0-9_.]*"
syn match darkDirective "#[A-Za-z_][A-Za-z0-9_]*"
syn match darkTag "\%(\w\|)\|\]\|\.\)\@<!\.\h\w*"
syn match darkFunction "\<[A-Za-z_][A-Za-z0-9_]*\ze\s*(" 
syn match darkDecl "^\s*[A-Za-z_][A-Za-z0-9_]*\ze\s*::"

syn match darkNumber "\<\d[0-9_]*\%(\.\d[0-9_]*\)\?\%([eE][+-]\?\d\+\)\?[A-Za-z0-9]*\>"
syn match darkNumber "\<0[xX][0-9a-fA-F_]\+[A-Za-z0-9]*\>"
syn match darkNumber "\<0[bB][01_]\+[A-Za-z0-9]*\>"

syn match darkEscape contained "\\\%([nrt0\\'\"]\|x\x\x\|u{\x\+}\)"
syn region darkString start=+"+ skip=+\\\\\|\\"+ end=+"+ contains=darkEscape,darkInterp
syn region darkInterp contained matchgroup=darkDelim start="{" end="}" contains=TOP
syn match darkChar "'\%([^\\']\|\\.\)'" contains=darkEscape

syn match darkOperator "->\|=>\|<=>\|::\|:=\|\.\.=\?\|[-+*/%&|^!<>=~?]\+"

syn keyword darkTodo contained TODO FIXME XXX NOTE SAFETY
syn region darkDocComment start="///" end="$" contains=darkTodo,@Spell keepend
syn region darkInnerDoc start="//!" end="$" contains=darkTodo,@Spell keepend
syn region darkLineComment start="//" end="$" contains=darkTodo,@Spell keepend
syn region darkBlockComment start="/\*" end="\*/" contains=darkTodo,@Spell,darkBlockComment

hi def link darkKeyword Keyword
hi def link darkBoolean Boolean
hi def link darkType Type
hi def link darkConstType Type
hi def link darkAttribute PreProc
hi def link darkDirective Macro
hi def link darkTag Constant
hi def link darkFunction Function
hi def link darkDecl Function
hi def link darkNumber Number
hi def link darkString String
hi def link darkChar Character
hi def link darkEscape SpecialChar
hi def link darkDelim Delimiter
hi def link darkOperator Operator
hi def link darkTodo Todo
hi def link darkDocComment SpecialComment
hi def link darkInnerDoc SpecialComment
hi def link darkLineComment Comment
hi def link darkBlockComment Comment

let b:current_syntax = "dark"
