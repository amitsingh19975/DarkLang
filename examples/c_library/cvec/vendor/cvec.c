#include "cvec.h"

#ifndef CVEC_SCALE
#define CVEC_SCALE 1
#endif

int cvec_dot(int ax, int ay, int bx, int by) {
    return (ax * bx + ay * by) * CVEC_SCALE;
}

int cvec_len_sq(int x, int y) {
    return (x * x + y * y) * CVEC_SCALE;
}
