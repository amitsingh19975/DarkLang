```dil setup
func.func @example(%a: i32, %b: i32, %c: i1, %x: f64, %y: f64, %n: index, %w: i64, %f: f32)
```

## arith.addi
```dil
%r = arith.addi %a, %b : i32
```

## arith.subi
```dil
%r = arith.subi %a, %b : i32
```

## arith.muli
```dil
%r = arith.muli %a, %b : i32
```

## arith.divsi
```dil
%r = arith.divsi %a, %b : i32
```

## arith.divui
```dil
%r = arith.divui %a, %b : i32
```

## arith.remsi
```dil
%r = arith.remsi %a, %b : i32
```

## arith.remui
```dil
%r = arith.remui %a, %b : i32
```

## arith.ceildivsi
```dil
%r = arith.ceildivsi %a, %b : i32
```

## arith.ceildivui
```dil
%r = arith.ceildivui %a, %b : i32
```

## arith.floordivsi
```dil
%r = arith.floordivsi %a, %b : i32
```

## arith.andi
```dil
%r = arith.andi %a, %b : i32
```

## arith.ori
```dil
%r = arith.ori %a, %b : i32
```

## arith.xori
```dil
%r = arith.xori %a, %b : i32
```

## arith.shli
```dil
%r = arith.shli %a, %b : i32
```

## arith.shrsi
```dil
%r = arith.shrsi %a, %b : i32
```

## arith.shrui
```dil
%r = arith.shrui %a, %b : i32
```

## arith.maxsi
```dil
%r = arith.maxsi %a, %b : i32
```

## arith.maxui
```dil
%r = arith.maxui %a, %b : i32
```

## arith.minsi
```dil
%r = arith.minsi %a, %b : i32
```

## arith.minui
```dil
%r = arith.minui %a, %b : i32
```

## arith.addf
```dil
%r = arith.addf %x, %y : f64
```

## arith.subf
```dil
%r = arith.subf %x, %y : f64
```

## arith.mulf
```dil
%r = arith.mulf %x, %y : f64
```

## arith.divf
```dil
%r = arith.divf %x, %y : f64
```

## arith.remf
```dil
%r = arith.remf %x, %y : f64
```

## arith.maximumf
```dil
%r = arith.maximumf %x, %y : f64
```

## arith.minimumf
```dil
%r = arith.minimumf %x, %y : f64
```

## arith.maxnumf
```dil
%r = arith.maxnumf %x, %y : f64
```

## arith.minnumf
```dil
%r = arith.minnumf %x, %y : f64
```

## arith.negf
```dil
%r = arith.negf %x : f64
```

## arith.scaleb
```dil
%r = arith.scaleb %x, %w : f64, i64
```

## arith.cmpi
```dil
%less = arith.cmpi slt, %a, %b : i32
```

## arith.cmpf
```dil
%less = arith.cmpf olt, %x, %y : f64
```

## arith.constant
```dil
%one = arith.constant 1 : i32
%half = arith.constant 0.5 : f64
```

## arith.select
```dil
%larger = arith.select %c, %a, %b : i32
```

## arith.addui_extended
```dil
%sum, %overflowed = arith.addui_extended %a, %b : i32, i1
```

## arith.mulsi_extended
```dil
%low, %high = arith.mulsi_extended %a, %b : i32
```

## arith.mului_extended
```dil
%low, %high = arith.mului_extended %a, %b : i32
```

## arith.assume_range
```dil
%r = arith.assume_range %a {lo = 0 : i32, hi = 100 : i32} : i32
```

## arith.extsi
```dil
%r = arith.extsi %a : i32 to i64
```

## arith.extui
```dil
%r = arith.extui %a : i32 to i64
```

## arith.sitofp
```dil
%r = arith.sitofp %a : i32 to f64
```

## arith.uitofp
```dil
%r = arith.uitofp %a : i32 to f64
```

## arith.trunci
```dil
%r = arith.trunci %a : i32 to i8
```

## arith.extf
```dil
%r = arith.extf %f : f32 to f64
```

## arith.truncf
```dil
%r = arith.truncf %x : f64 to f32
```

## arith.fptosi
```dil
%r = arith.fptosi %x : f64 to i64
```

## arith.fptoui
```dil
%r = arith.fptoui %x : f64 to i64
```

## arith.index_cast
```dil
%r = arith.index_cast %n : index to i64
```

## arith.index_castui
```dil
%r = arith.index_castui %n : index to i64
```

## arith.bitcast
```dil
%r = arith.bitcast %f : f32 to i32
```
