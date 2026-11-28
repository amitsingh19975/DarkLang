# Aliases

Two kinds, written at file level:

```text
#name = attribute
!name = type
```

Both may end with an optional `;`. There are no symbol aliases (MLIR has none): `@name` is only
ever a reference.

## Names

An alias name is parsed as a value name: an identifier, a number or a dotted path. A type alias name may also be a quoted string
(`!"two words"`). An attribute alias name may not: `#"` starts a raw string (`#"a {b} \n"#`, `##"..."##`), and MLIR has no quoted alias names
either.

```text
#config  = {level = 3 : i32}
#7       = 1
#opts.fast = true
#raw     = #"text with "quotes" and {braces}"#
!elem    = f32
!8       = i8
!my.index = index
```

## Use

```text
#derived = [#config, {inner = #config}]     // a reference needs the `#`
!pair    = tuple<!elem, !elem>               // a type reference needs the `!`
```

A bare name is **not** a reference: `#b = a` is the builtin type named `a`, not alias `#a`.

## Lookup order

For `#name` and `!name`, the first rule that applies wins:

1. a declared alias of that name (and no `<` follows: aliases have no parameters);
2. the dialect that owns the name, if any (`#affine.map<...>`, `!test.pair(...)`);
3. generic `<...>` parameters, or a plain value when nothing follows.

Alias before dialect is MLIR's order. A name used before its alias is declared resolves by rule 2
or 3, and the converter reports an unknown alias later.

## Self reference

An alias is declared **before** its value is parsed, so a type alias may mention itself, which is
how recursive types are written:

```text
!node = !my.struct<i32, !node>
```

## Duplicates

Defining a name twice in one namespace is `E080`, reported at the second name with a note
(`E081`, "is first defined here") at the first. The first definition stays in force and the second
item still parses, so the tree is complete. `#a` and `!a` are different namespaces and never
collide.

```text
error[E080]: duplicate attribute alias a
 2 | #a = 2;
 1 | #a = 1;
   |  ~ a is first defined here
```

## CST

`AttrAlias` / `TypeAlias` nodes holding `#`/`!`, a `Name`, `=`, an `AliasValue`, and the optional
`;`. References are `AttrRef` / `TypeRef` nodes.
