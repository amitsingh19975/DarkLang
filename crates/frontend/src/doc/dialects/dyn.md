```dil setup
func.func @example(%data: !llvm.ptr, %vt: !llvm.ptr, %a: i32)
```

## dyn.call
Calls a method of a trait object: the data pointer, its vtable, the trait and the method's slot.

```dil
%r = dyn.call %data, %vt, "Writer"[0](%a) : (i32) -> i64
```

## dyn.slot_word
Reads one word of a vtable slot.

```dil
%w = dyn.slot_word %vt, "Writer"[0] : index
```
