" Lightweight fallback syntax highlighting for Dark Intermediate Language (.dil).
" When dark-lsp attaches, LSP semantic tokens provide full compiler-accurate highlighting.

if exists("b:current_syntax")
  finish
endif

syn match   dilComment   "//.*$" contains=@Spell
syn region  dilString    start=+"+ skip=+\\\\\|\\"+ end=+"+
syn match   dilNumber    "\<-\?\d\+\(\.\d\+\)\?\([eE][+-]\?\d\+\)\?\>"
syn match   dilNumber    "\<0x[0-9a-fA-F]\+\>"
syn match   dilValue     "%[A-Za-z0-9_$.#-]\+"
syn match   dilSymbol    "@[A-Za-z0-9_$.:]\+"
syn match   dilBlock     "\^[A-Za-z0-9_$.-]\+"
syn match   dilAttr      "#[A-Za-z0-9_$.-]\+"
syn match   dilTypeAlias "![A-Za-z0-9_$.-]\+"
syn match   dilOp        "\<[a-z][a-z0-9_]*\.[a-z][a-z0-9_.]*\>"
syn match   dilIntType   "\<[su]\?i\d\+\>"
syn keyword dilType      f16 bf16 f32 f64 f80 f128 ppcf128 tf32 f8E3M4 f8E4M3 f8E4M3FN f8E4M3FNUZ f8E4M3B11FNUZ f8E5M2 f8E5M2FNUZ f8E8M0FNU f8E5M3FNU f6E2M3FN f6E3M2FN f4E2M1FN mxi8 token opaque index none tensor memref vector complex tuple struct union array ptr
syn keyword dilKeyword   module public private nested attributes where loc to into step iter_args shared_outs ins outs clobbers volatile else if case default label

hi def link dilComment   Comment
hi def link dilString    String
hi def link dilNumber    Number
hi def link dilValue     Identifier
hi def link dilSymbol    Function
hi def link dilBlock     Label
hi def link dilAttr      PreProc
hi def link dilTypeAlias Type
hi def link dilOp        Statement
hi def link dilIntType   Type
hi def link dilType      Type
hi def link dilKeyword   Keyword

let b:current_syntax = "dil"
