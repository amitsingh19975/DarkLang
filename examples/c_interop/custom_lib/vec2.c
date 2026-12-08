#include "vec2.h"

int vec2_dot(const vec2_Vec2 *a, const vec2_Vec2 *b) {
    return a->x * b->x + a->y * b->y;
}

void vec2_scale(vec2_Vec2 *v, int k) {
    v->x *= k;
    v->y *= k;
}
