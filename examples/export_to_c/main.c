#include <stdio.h>
#include "darkmath.h"

int main(void) {
    int64_t sum = dark_add(20, 22);
    int64_t f10 = dark_fib(10);
    DarkVec2 v = { 3.0, 4.0 };
    double lsq = dark_vec2_len_sq(&v);

    printf("[C calling Dark] dark_add(20, 22) = %lld\n", (long long)sum);
    printf("[C calling Dark] dark_fib(10) = %lld\n", (long long)f10);
    printf("[C calling Dark] dark_vec2_len_sq({3, 4}) = %.1f\n", lsq);

    /* 42 + 55 + 25 = 122 */
    return (int)(sum + f10 + (int64_t)lsq);
}
