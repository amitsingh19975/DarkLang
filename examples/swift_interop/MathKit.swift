import Foundation

public struct Vec2 {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public func lengthSq() -> Double {
        return x * x + y * y
    }

    public func scaled(_ factor: Double) -> Vec2 {
        return Vec2(x: x * factor, y: y * factor)
    }
}

public class Counter {
    public var value: Int64

    public init(start: Int64) {
        self.value = start
    }

    public func add(_ delta: Int64) {
        self.value += delta
    }

    public func get() -> Int64 {
        return self.value
    }
}

public func fib(_ n: Int64) -> Int64 {
    if n <= 1 { return n }
    var a: Int64 = 0
    var b: Int64 = 1
    for _ in 2...n {
        let next = a + b
        a = b
        b = next
    }
    return b
}

public func greet(_ name: String) -> String {
    return "Hello from Apple Swift 6, \(name)!"
}
