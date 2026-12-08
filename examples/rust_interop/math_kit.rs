#[repr(C)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
pub enum ScaleMode {
    Normal = 1,
    Boost = 10,
}

pub fn fib(n: i64) -> i64 {
    if n <= 1 {
        return n;
    }
    let (mut a, mut b) = (0i64, 1i64);
    for _ in 2..=n {
        let next = a + b;
        a = b;
        b = next;
    }
    b
}

pub fn sum_squares(n: i64) -> i64 {
    (1..=n).map(|x| x * x).sum()
}

#[unsafe(no_mangle)]
pub extern "C" fn vec2_dot(a: *const Vec2, b: *const Vec2) -> f64 {
    let (va, vb) = unsafe { (&*a, &*b) };
    va.x * vb.x + va.y * vb.y
}
